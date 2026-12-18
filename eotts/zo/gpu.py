"""The GPU side of the zero-order search: TerraDiT renderer and the V3 verifier in the loop.

Renderer: the model, conditioning, sampler, decoder, precision and batching of the Study 2
generation (eotts/bon/generate.py); only the initial noise differs, built by NoiseBook. Images are
written to a temporary name and renamed, so a power cut never leaves a truncated kNN.png.

LoopScorer: V3 of Study 2 (InternVL3-2B, P1: P("Yes") to the VQAScore question), one tile per
batch (the 4 neighbours of an iteration share one caption, so no padding).

Each is loaded for its phase and released after it, so the two never share the GPU.
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np

from eotts.bon.sets import sample_seed
from eotts.npzio import save_npz_atomic
from eotts.provenance import ensure_terradit_importable
from eotts.zo.search import NoiseBook


def randn_cpu(shape, seed):
    import torch
    return torch.randn(*shape, generator=torch.Generator().manual_seed(int(seed)))


def gpu_mem() -> str:
    """GPU memory held by this process (a slowdown with high 'reserved' points to spill into shared memory)."""
    try:
        import torch
        if torch.cuda.is_available():
            return (f"gpu allocated {torch.cuda.memory_allocated() / 2**30:.1f} GB, "
                    f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB")
    except ImportError:
        pass
    return ""


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class Renderer:
    def __init__(self, split, *, model="omega_base", precision="bf16", num_steps=100, batch_size=32,
                 data_root="data/terradit", subset_root="data/git10m_subset", weights_root="data/weights"):
        ensure_terradit_importable()
        import torch
        from terradit.generation import build_inference_model, load_text_vae
        from terradit.data.dataset import build_dataset
        from terradit.generate import split_paths
        from terradit.hf import resolve_checkpoint
        from eotts.bon.generate import FAMILY
        from eotts.data.git10m_subset import Git10MSubset

        if precision not in ("bf16", "fp32"):
            raise ValueError(precision)
        self.split, self.num_steps, self.batch_size, self.precision = split, num_steps, batch_size, precision
        self.family = FAMILY[model]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = os.path.dirname(resolve_checkpoint(model, checkpoints_root=weights_root))
        self.net = build_inference_model(self.family, None, ckpt, self.device)
        _, self.clip, self.vae = load_text_vae(self.device)
        sp = split_paths(data_root, split)
        self.ds = build_dataset(self.family, data_root, hf_dataset=Git10MSubset(os.path.join(subset_root, split)),
                                split="test", vae_on_the_fly=True, metadata_path=sp["metadata_path"],
                                inst_meta_path=sp["inst_meta_path"], loc_embed_path=sp["loc_embed_path"])
        self._cache = {}

    def _item(self, row):
        import torch
        if row not in self._cache:
            self._cache.clear()
            it = self.ds[row]
            if os.path.splitext(it[-1])[0] != os.path.splitext(self.ds.metadata[row]["img_name"])[0]:
                raise ValueError("dataset row mismatch")
            self._cache[row] = [x for x in it if torch.is_tensor(x)]
        return self._cache[row]

    def render(self, tasks, tiles, lam, path_of, log=print):
        """tasks: [(tile_index, k, pivot_hist)]; path_of(tile_index, k) -> PNG path."""
        import torch
        from torch.utils.data._utils.collate import default_collate
        from terradit.generation import decode_latents, save_images
        from terradit.sampling.samplers import euler_sampler
        from terradit.training.train_terradit import build_model_kwargs

        book = NoiseBook(randn_cpu, sample_seed, self.split, lam, (self.net.in_channels, 32, 32))
        if self.precision == "bf16" and self.device == "cuda":
            ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            ctx = lambda: torch.autocast(self.device if self.device == "cuda" else "cpu", enabled=False)
        t0, done = time.time(), 0
        for b in range(0, len(tasks), self.batch_size):
            chunk = tasks[b:b + self.batch_size]
            batch = default_collate([self._item(tiles[t]["row"]) for t, _, _ in chunk])
            _, _, kw = build_model_kwargs(self.family, batch, self.clip, self.device, 0, 1)
            kw["dropout_probs"] = None                       # condition_type omega: every primitive
            noise = torch.stack([book.noise(tiles[t]["hf_idx"], k, hist) for t, k, hist in chunk]).to(self.device)
            with torch.no_grad(), ctx():
                lat = euler_sampler(self.net, noise, num_steps=self.num_steps, cfg_scale=0.0,
                                    path_type="linear", **kw)
            imgs = decode_latents(self.vae, lat.to(torch.float32), self.device)
            paths = [path_of(t, k) for t, k, _ in chunk]
            for p in paths:
                os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = [p[:-4] + ".partial.png" for p in paths]
            save_images(imgs, tmp)
            for a, p in zip(tmp, paths):
                os.replace(a, p)
            done += len(chunk)
            if (b // self.batch_size) % 10 == 0 or done == len(tasks):
                el = time.time() - t0
                log(f"  render {done}/{len(tasks)}  {el / done:.2f} s/image  eta {(len(tasks) - done) * el / done / 3600:.1f} h"
                    f"  {gpu_mem()}")
        return (time.time() - t0) / max(done, 1)

    def close(self):
        del self.net, self.clip, self.vae, self.ds
        free_gpu()


PAD_TO = 16      # Study 2 scored the 16 samples of a tile in one batch


def score_padded(verifier, images, caption, question, pad_to=PAD_TO) -> np.ndarray:
    """V3 scores of `images` computed in a batch of exactly `pad_to` (the images repeated).

    In bf16 the GPU picks its kernels by batch shape, so a batch of 4 gave scores up to 0.056 away
    from the batch of 16 of Study 2 (batch check of 2026-12-18, amendment 3). Each image is scored
    independently of the others in its batch, so repeating the images reproduces the batch shape
    of Study 2 without changing what is scored.
    """
    n = len(images)
    if n > pad_to:
        raise ValueError(f"{n} images > batch {pad_to}")
    batch = (list(images) * (-(-pad_to // n)))[:pad_to]
    s = verifier.score(batch, [caption] * pad_to, template=question)
    return np.asarray(s, np.float64)[:n]


class LoopScorer:
    def __init__(self, device=None):
        import torch
        from eotts.scoring.vlm import QUESTION, VlmVerifier
        from eotts.study3.verifiers import V3_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.v = VlmVerifier(V3_MODEL, self.device)
        self.question = QUESTION

    def score_images(self, images, caption) -> np.ndarray:
        return score_padded(self.v, images, caption, self.question)

    def score_tiles(self, tile_idx, ks, state, path_of, caption_of, save_state, every=100, log=print):
        """Fills state["scores"][t, ks] for each tile; saves the state every `every` tiles."""
        from PIL import Image
        t0 = time.time()
        for n, t in enumerate(tile_idx):
            ims = [Image.open(path_of(t, k)).convert("RGB") for k in ks]
            state["scores"][t, ks] = self.score_images(ims, caption_of(t))
            if (n + 1) % every == 0 or n + 1 == len(tile_idx):
                save_state(state)
                el = time.time() - t0
                log(f"  V3 {n + 1}/{len(tile_idx)} tiles  {el / (n + 1) / len(ks):.3f} s/image  "
                    f"eta {(len(tile_idx) - n - 1) * el / (n + 1) / 3600:.1f} h")
        return (time.time() - t0) / max(len(tile_idx) * len(ks), 1)

    def close(self):
        del self.v
        free_gpu()


def save_state(path, state, meta_arrays):
    save_npz_atomic(path, scores=state["scores"], pivot=state["pivot"], **meta_arrays)
