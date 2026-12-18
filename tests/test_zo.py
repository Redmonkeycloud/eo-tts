"""Study 3, part B (protocol v3, amendment 1): zero-order search. No model is loaded."""
import json
import os

import numpy as np
import pytest
import torch

from eotts.bon.sets import sample_seed
from eotts.data.subsets import permutation
from eotts.zo import search as zs
from eotts.zo.analyze import analyze_zo, take2
from eotts.zo.gpu import randn_cpu
from eotts.zo.tuning import choose_lambda, write_stune_list

SHAPE = (4, 8, 8)


def test_indices_and_seeds():
    assert [zs.zo_k(i, j) for i in (1, 2, 3) for j in range(4)] == list(range(16, 28))
    assert all(zs.zo_ij(zs.zo_k(i, j)) == (i, j) for i in (1, 2, 3) for j in range(4))
    s = {zs.eps_seed("random", 7, i, j) for i in (1, 2, 3) for j in range(4)}
    assert len(s) == 12 and not s & {sample_seed("random", 7, k) for k in range(16)}


def test_noisebook():
    book = zs.NoiseBook(randn_cpu, sample_seed, "random", 0.4, SHAPE)
    hist = np.array([2, 17, 17, -1])
    assert torch.equal(book.noise(5, 3, hist), randn_cpu(SHAPE, sample_seed("random", 5, 3)))   # = Study 2 noise
    n17 = book.noise(5, 17, hist)                         # iteration 1 neighbour of sample 2
    assert torch.allclose(n17, zs.mix(book.noise(5, 2, hist), randn_cpu(SHAPE, zs.eps_seed("random", 5, 1, 1)), 0.4))
    n22 = book.noise(5, 22, hist)                         # iteration 2 neighbour of sample 17
    assert torch.allclose(n22, zs.mix(n17, randn_cpu(SHAPE, zs.eps_seed("random", 5, 2, 2)), 0.4))
    big = zs.mix(torch.randn(200_000), torch.randn(200_000), 0.6)
    assert abs(float(big.std()) - 1) < 0.01               # keeps N(0, I)


def test_update_pivot():
    row = np.full(28, np.nan)
    row[[1, 16, 17, 18, 19]] = [0.5, 0.4, 0.5, 0.3, 0.2]
    assert zs.update_pivot(row, 1, 1) == 1                 # tie keeps the pivot
    row[18] = 0.9
    assert zs.update_pivot(row, 1, 1) == 18
    row[19] = np.nan
    with pytest.raises(ValueError):
        zs.update_pivot(row, 1, 1)


def fake_score(t, k):
    return float((np.sin(13.1 * t + 7.7 * k) + 1) / 2)


def make_run(tmp_path, T=6, lam=0.4, fail_after=None):
    base = np.array([[fake_score(t, k) for k in range(4)] for t in range(T)])
    tiles = [{"hf_idx": 100 + t, "stem": f"s{t}"} for t in range(T)]
    path = lambda t, k: os.path.join(tmp_path, f"{t}_{k}.png")
    calls = {"render": 0, "score": 0}

    def render(todo):
        for t, k, hist in todo:
            assert (hist[:k // 4 - 3] >= 0).all() if k >= 16 else True
            open(path(t, k), "w").close()
        calls["render"] += len(todo)

    def score(need, ks, state):
        for t in need:
            if fail_after is not None and calls["score"] >= fail_after:
                raise KeyboardInterrupt
            state["scores"][t, ks] = [fake_score(t, k) for k in ks]
            calls["score"] += 1
    return base, tiles, path, render, score, calls


def test_run_search_resumes(tmp_path):
    base, tiles, path, render, score, _ = make_run(tmp_path / "a")
    os.makedirs(tmp_path / "a")
    ref = zs.run_search(zs.init_state(base), tiles, "random", 0.4, render=render, score=score,
                        save_state=lambda s: None, image_path=path, log=lambda m: None)
    assert (ref["pivot"] >= 0).all()
    sel = zs.selections(ref)
    assert np.array_equal(sel["zo/4"], base.argmax(1))
    v = [zs.selected_score(ref, i) for i in range(4)]
    assert all((v[i + 1] >= v[i]).all() for i in range(3))   # never worse than the previous pivot

    os.makedirs(tmp_path / "b")
    saved = {}
    base, tiles, path, render, score, calls = make_run(tmp_path / "b", fail_after=8)
    st = zs.init_state(base)
    with pytest.raises(KeyboardInterrupt):
        zs.run_search(st, tiles, "random", 0.4, render=render, score=score,
                      save_state=lambda s: saved.update(s), image_path=path, log=lambda m: None)
    _, _, _, render2, score2, calls2 = make_run(tmp_path / "b")
    out = zs.run_search(st, tiles, "random", 0.4, render=render2, score=score2,
                        save_state=lambda s: None, image_path=path, log=lambda m: None)
    assert np.array_equal(out["pivot"], ref["pivot"]) and np.allclose(out["scores"], ref["scores"], equal_nan=True)
    assert calls2["render"] == 6 * 4                      # only iteration 3: finished images are not redone


def test_reuse_rows(tmp_path):
    os.makedirs(tmp_path / "s")
    base, tiles, path, render, score, _ = make_run(tmp_path / "s", T=4)
    src = zs.run_search(zs.init_state(base), tiles, "random", 0.4, render=render, score=score,
                        save_state=lambda s: None, image_path=path, log=lambda m: None)
    big_tiles = tiles + [{"hf_idx": 999, "stem": "x"}]
    big_base = np.vstack([base, [[0.1, 0.2, 0.3, 0.4]]])
    big_base[1, 0] += 1e-3                                   # tile 1: other base scores -> searched anew
    st = zs.init_state(big_base)
    copied = []
    stats = zs.reuse_rows(st, big_tiles, src, tiles, lambda t, s: copied.append((t, s)))
    assert stats["copied"] == 3 and stats["base_scores_differ"] == 1 and copied == [(0, 0), (2, 2), (3, 3)]
    assert np.array_equal(st["pivot"][[0, 2, 3]], src["pivot"][[0, 2, 3]]) and (st["pivot"][[1, 4], 1:] < 0).all()


def test_choose_lambda():
    def st(vals):
        T = len(vals)
        s = np.full((T, 28), 0.0)
        s[:, 27] = vals
        return {"scores": s, "pivot": np.tile([0, 0, 0, 27], (T, 1))}
    r = choose_lambda({0.2: st([0.5, 0.6]), 0.4: st([0.7, 0.7]), 0.6: st([0.7, 0.7]), 0.8: st([0.1, 0.2])})
    assert r["chosen_lambda"] == 0.4                         # tie with 0.6 -> smaller


def test_take2():
    a, b = np.arange(12).reshape(3, 4), 100 + np.arange(6).reshape(3, 2)
    assert take2(a, b, np.array([0, 4, 5])).tolist() == [0, 102, 105]


def test_stune_list(tmp_path):
    rows = [{"img_name": f"t{i}.jpg", "hf_idx": 1000 + i} for i in range(800)]
    d = tmp_path / "spatial"
    os.makedirs(d)
    json.dump(rows, open(d / "metadata.json", "w"))
    perm = permutation(800, 0)
    s500 = tmp_path / "s500.json"
    json.dump({"tiles": [rows[i] for i in perm[:500]]}, open(s500, "w"))
    out = write_stune_list(str(d), str(s500), str(tmp_path / "stune.json"))
    t = json.load(open(out))["tiles"]
    assert len(t) == 200 and [x["img_name"] for x in t] == [rows[i]["img_name"] for i in perm[500:700]]
    json.dump({"tiles": [rows[i] for i in perm[1:501]]}, open(s500, "w"))
    with pytest.raises(ValueError):
        write_stune_list(str(d), str(s500), str(tmp_path / "stune2.json"))


def test_analyze_zo_smoke():
    rng = np.random.default_rng(0)
    T, D = 40, 6
    v3 = rng.random((T, 16)).astype(np.float32)
    st = zs.init_state(v3[:, :4].astype(np.float64))
    st["scores"][:, 16:] = rng.random((T, 12)).astype(np.float32)
    for i in (1, 2, 3):
        for t in range(T):
            st["pivot"][t, i] = zs.update_pivot(st["scores"][t], int(st["pivot"][t, i - 1]), i)
    gt = {f: rng.normal(size=(T, D)) for f in ("inception", "dino")}
    sc2 = {**{f"evaluators.{m}": rng.random((T, 16)) for m in ("clip_cos", "lpips", "ssim")},
           **{f"{f}.samples": rng.normal(size=(T, 16, D)) for f in gt}, **{f"{f}.gt": gt[f] for f in gt}}
    scz = {**{f"evaluators.{m}": rng.random((T, 12)) for m in ("clip_cos", "lpips", "ssim")},
           **{f"{f}.samples": rng.normal(size=(T, 12, D)) for f in gt}}
    r = analyze_zo(sc2, scz, st, v3, "S500", 0.4, b_kid=10)
    assert r["complete"] and r["selections"]["ZO/4"]["fid"] == r["selections"]["BoN/4"]["fid"]
    assert set(r["endpoints"]["family_zo16_vs_bon16"]) == {"clip_cos", "fid"}
    assert r["selections"]["ZO/16"]["v3"] >= r["selections"]["ZO/4"]["v3"]
    assert "ci_low" in r["comparisons"]["ZO/16 - BoN/16"]["fid"]


def test_max_iters(tmp_path):
    os.makedirs(tmp_path / "m")
    base, tiles, path, render, score, _ = make_run(tmp_path / "m")
    st = zs.init_state(base)
    for n in range(1, 4):
        zs.run_search(st, tiles, "random", 0.4, render=render, score=score, save_state=lambda s: None,
                      image_path=path, log=lambda m: None, max_iters=1)
        assert (st["pivot"][:, n] >= 0).all() and (n == 3 or (st["pivot"][:, n + 1] < 0).all())
    assert zs.finished(st)


def test_score_padded():
    from eotts.zo.gpu import score_padded
    seen = []

    class V:
        def score(self, images, captions, template=None):
            seen.append(len(images))
            return torch.tensor([float(i) for i in images])
    out = score_padded(V(), [3, 1, 4, 1], "c", "q")
    assert seen == [16] and out.tolist() == [3, 1, 4, 1]
    assert score_padded(V(), list(range(16)), "c", "q").tolist() == list(range(16))
