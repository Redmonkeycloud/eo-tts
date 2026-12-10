"""Study 3 (protocol v3), part A: prompt variants, scoring passes, analysis. No model is loaded."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from eotts.study3 import analyze as an
from eotts.study3.verifiers import PROMPTS, component, plan, prompt_score, rule_scores, split_sentences


def test_split_sentences():
    c = "The image shows a field. A road crosses it from left to right. Trees line the road."
    assert split_sentences(c) == ["The image shows a field.", "A road crosses it from left to right.",
                                  "Trees line the road."]
    assert split_sentences("no sentence break at all") == ["no sentence break at all"]
    # a fragment shorter than 3 words joins the sentence before it
    assert split_sentences("A dry plain with plots. Approx. Three hundred metres wide.") == \
        ["A dry plain with plots. Approx.", "Three hundred metres wide."]


def test_prompt_scores():
    a = {"yes": np.array([0.2, 0.5]), "no": np.array([0.7, 0.5]), "yes_mean": np.array([0.1, 0.3])}
    assert np.allclose(prompt_score(a, "P1"), [0.2, 0.5])
    assert np.allclose(prompt_score(a, "P3"), [0.1, 0.3])
    assert np.allclose(prompt_score(a, "P4"), np.log([0.2, 0.5]) - np.log([0.7, 0.5]))
    assert np.isfinite(prompt_score({"yes": np.array([0.0]), "no": np.array([0.0])}, "P4")).all()


def test_plan():
    p = plan({"v3_internvl3_2b": "P2", "internvl3_1b": "P1", "smolvlm2_500m": "P3", "smolvlm2_256m": "P4"})
    assert p["rules"][:4] == ["v3_internvl3_2b:P1", "v3_internvl3_2b:P2", "v3_internvl3_2b:P3", "v3_internvl3_2b:P4"]
    assert "smolvlm2_500m:P3" in p["rules"] and "smolvlm2_500m:q3" in p["passes"]
    assert "internvl3_1b:q2" not in p["passes"] and "internvl3_1b:q3" not in p["passes"]
    assert p["passes"].count("v3_internvl3_2b:q1") == 1           # P1 and P4 share one pass


class FakeVlm:
    """Stands in for VlmVerifier: P(yes) depends on image brightness and caption length."""
    calls = []

    def __init__(self, name, device):
        self.name = name

    def score(self, images, captions, return_no=False, template="{}", return_all=False):
        FakeVlm.calls.append((len(images), captions[0], template))
        b = torch.tensor([np.asarray(im, np.float64).mean() / 255 for im in images])
        y = b * 0.5 + 0.01 * len(captions[0]) % 0.3
        return {"yes": y, "no": 1 - y, "yes_any": y, "no_any": 1 - y}


class FakeSubset:
    def __init__(self, caps):
        self.caps = caps

    def __getitem__(self, i):
        return {"caption": self.caps[i], "image": Image.new("RGB", (8, 8), (i * 10, 0, 0))}


def test_scoring_passes_resume(tmp_path, monkeypatch):
    import eotts.scoring.vlm as vlm
    from eotts.scoring.score_run import load_scores, score_images
    monkeypatch.setattr(vlm, "VlmVerifier", FakeVlm)
    T, K = 3, 4
    tiles = [{"hf_idx": i, "img_name": f"t{i}.png", "stem": f"t{i}"} for i in range(T)]
    for t in tiles:
        for k in range(K):
            Image.new("RGB", (8, 8), (20 * k + t["hf_idx"], 40, 40)).save(tmp_path / f"{t['stem']}_{k}.png")
    caps = ["One sentence only here.", "First sentence is here. Second sentence is here.", "A. B c d e f."]
    kw = dict(tiles=tiles, image_path=lambda t, k: str(tmp_path / f"{t['stem']}_{k}.png"), ks=list(range(K)),
              out_dir=str(tmp_path / "run"), subset=FakeSubset(caps), device="cpu", components=())
    score_images(vlm_passes=("internvl3_1b:q1", "internvl3_1b:q3"), **kw)
    sc = load_scores(str(tmp_path / "run"))
    assert sc[f"{component('internvl3_1b', 'q1')}.yes"].shape == (T, K)
    n = sc[f"{component('internvl3_1b', 'q3')}.n_sent"]
    assert n[0, 0] == 1 and n[1, 0] == 2
    assert all(c[0] == K for c in FakeVlm.calls)                  # batch = the K samples of one tile
    r = rule_scores(sc, ["internvl3_1b:P1", "internvl3_1b:P4", "internvl3_1b:P3"])
    assert r["internvl3_1b:P3"].shape == (T, K)
    # a second call does nothing: every pass is done
    FakeVlm.calls.clear()
    score_images(vlm_passes=("internvl3_1b:q1",), **kw)
    assert FakeVlm.calls == []


def _fake_scores(T=60, K=16, D=6, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(T, K))
    sc = {"evaluators.clip_cos": 0.28 + 0.01 * q + 0.002 * rng.normal(size=(T, K)),
          "evaluators.lpips": 0.34 + 0.01 * rng.normal(size=(T, K)),
          "evaluators.ssim": 0.26 + 0.01 * rng.normal(size=(T, K))}
    for f in ("inception", "dino"):
        sc[f"{f}.gt"] = rng.normal(size=(T, D))
        sc[f"{f}.samples"] = sc[f"{f}.gt"][:, None, :] + 0.5 + 0.3 * rng.normal(size=(T, K, D)) - 0.1 * q[..., None]
    return sc, q


def test_analysis_runs_and_fid_resume(tmp_path):
    sc, q = _fake_scores()
    rng = np.random.default_rng(1)
    v3 = q + 0.5 * rng.normal(size=q.shape)
    rules = {"v3_internvl3_2b:P1": v3.copy(), "smolvlm2_256m:P1": q + 2 * rng.normal(size=q.shape)}
    r = an.analyze_v3(sc, "S500", rules, v3, b_kid=60, cache=str(tmp_path), replicate="v3_internvl3_2b:P1")
    assert r["complete"] and r["replicate_check"]["pass"] and r["replicate_check"]["same_selection_n16"] == 1.0
    c = r["rules"]["smolvlm2_256m:P1"]["16"]
    for m in ("clip_cos", "lpips", "ssim", "kid_inception", "kid_dino", "fid"):
        assert "diff_vs_mean_draw" in c[m] and "diff_vs_v3" in c[m]
    assert set(r["endpoints"]["F1_vs_mean_draw"]) == {"clip_cos/smolvlm2_256m:P1", "fid/smolvlm2_256m:P1"}
    # V3 recomputed equals V3: its differences to V3 are exactly zero
    assert r["rules"]["v3_internvl3_2b:P1"]["16"]["fid"]["diff_vs_v3"]["estimate"] == 0
    # resumed FID bootstrap = uninterrupted one
    fakes = {"a": sc["inception.samples"][:, 0], "b": sc["inception.samples"][:, 3]}
    w = an.tile_weights(60, 120, 7)
    full = an.fid_resampled(fakes, sc["inception.gt"], w)
    cache = str(tmp_path / "c")
    part = an.fid_resampled_resumable(fakes, sc["inception.gt"], w[:60], cache, "x")      # "interrupted" after 60
    os.replace(os.path.join(cache, "fid_x.npz"), os.path.join(cache, "fid_y.npz"))
    z = dict(np.load(os.path.join(cache, "fid_y.npz")))
    z = {k: (np.concatenate([v, np.full(60, np.nan)]) if v.ndim else v) for k, v in z.items()}
    np.savez(os.path.join(cache, "fid_y.npz"), **z)
    resumed = an.fid_resampled_resumable(fakes, sc["inception.gt"], w, cache, "y")
    for k in fakes:
        assert np.allclose(resumed[k], full[k]) and np.allclose(part[k], full[k][:60])


def test_checkpoint_resume_rewrites(tmp_path):
    """Resume from a checkpoint, then checkpoint again over the same file (failed on Windows when
    the loaded .npz was left open)."""
    from eotts.npzio import load_npz, save_npz_atomic
    from eotts.scoring.score_run import _resumable
    calls = []

    def compute(sl):
        calls.append(sl.start)
        if len(calls) == 3 and not os.path.exists(tmp_path / "stop"):
            open(tmp_path / "stop", "w").close()
            raise KeyboardInterrupt
        return {"s": np.arange(sl.start, sl.stop, dtype=np.float32)}

    with pytest.raises(KeyboardInterrupt):
        _resumable(str(tmp_path), "x", 10, 2, compute, ckpt_every=1)
    assert int(load_npz(str(tmp_path / "x.partial.npz"))["__done"]) == 4
    arr, part = _resumable(str(tmp_path), "x", 10, 2, compute, ckpt_every=1)
    assert np.array_equal(arr["s"], np.arange(10)) and calls[3] == 4
    save_npz_atomic(part, a=np.ones(2))
    assert load_npz(part)["a"].tolist() == [1, 1]


def test_quarantine_broken(tmp_path):
    from eotts.npzio import load_npz, quarantine_broken, save_json_atomic, save_npz_atomic
    save_npz_atomic(str(tmp_path / "vlm3_ok.npz"), a=np.arange(5))
    save_npz_atomic(str(tmp_path / "vlm3_cut.npz"), a=np.arange(100000))
    raw = open(tmp_path / "vlm3_cut.npz", "rb").read()
    open(tmp_path / "vlm3_cut.npz", "wb").write(raw[: len(raw) // 2])          # a power cut mid-write
    save_json_atomic({"x": 1}, str(tmp_path / "r.json"))
    open(tmp_path / "bad.json", "w").write('{"x": ')
    open(tmp_path / "vlm3_y.npz.tmp.npz", "w").write("junk")
    open(tmp_path / "other.npz", "w").write("not checked")
    moved = quarantine_broken([str(tmp_path)], log=lambda m: None,
                              only=lambda f: f.startswith("vlm3_") or f.endswith(".json"))
    assert sorted(os.path.basename(m) for m in moved) == ["bad.json", "vlm3_cut.npz"]
    assert os.path.exists(tmp_path / "vlm3_cut.npz.broken") and not os.path.exists(tmp_path / "vlm3_y.npz.tmp.npz")
    assert load_npz(str(tmp_path / "vlm3_ok.npz"))["a"].sum() == 10 and os.path.exists(tmp_path / "other.npz")
