# EO-TTS: Earth Observation Test-Time Scaling

**George Plessias** ([@Redmonkeycloud](https://github.com/Redmonkeycloud)) · supervised by **Ioannis Kakogeorgiou** ([@gkakogeorgiou](https://github.com/gkakogeorgiou))

MSc thesis, MSc in Artificial Intelligence, University of Piraeus and NCSR "Demokritos"

![TerraDiT-Ω-XL samples on Git-Spatial tiles: fp32 (top) vs bf16 autocast (bottom), same noise](docs/assets/fp32_vs_bf16.png)

*TerraDiT-Ω-XL, 100 Euler steps, same tiles and noise: fp32 (top) vs bf16 autocast (bottom). Mean PSNR 54.2 dB; bf16 is 1.7× faster on an RTX 3060 (6.3 vs 10.8 s per image).*

**EO-TTS** studies test-time scaling for Earth observation diffusion transformers: inference-only search
(Best-of-N, then zero-order search over the initial noise) over pretrained satellite image
generators, guided by remote-sensing and vision-language verifiers.

## Base model

All experiments build on **TerraDiT-Ω** (XL in the pilot, B from Study 2 on) by Wei, Sastry, Cher, Xing and Jacobs
(Multimodal Vision Research Lab, Washington University in St. Louis). Their code is pinned
here as a git submodule at commit `8d90f0d` and used unmodified.

| | Link |
| --- | --- |
| Paper (TerraDiT-Ω, ECCV 2026) | [arXiv:2606.31029](https://arxiv.org/abs/2606.31029) · [project page](https://brian-j-wei.github.io/terradit-omega/index.html) |
| Paper (TerraDiT-α/Σ) | [arXiv:2603.02172](https://arxiv.org/abs/2603.02172) · [project page](https://vishu26.github.io/terradit/index.html) |
| Code | [github.com/mvrl/TerraDiT](https://github.com/mvrl/TerraDiT) |
| Weights | [huggingface.co/MVRL/TerraDiT](https://huggingface.co/MVRL/TerraDiT) |
| Derived data and test splits | [huggingface.co/datasets/MVRL/TerraDiT-data](https://huggingface.co/datasets/MVRL/TerraDiT-data) |
| Imagery (Git-10M) | [huggingface.co/datasets/lcybuaa/Git-10M](https://huggingface.co/datasets/lcybuaa/Git-10M) |

## Citation

If you use this repository, its code, protocols or results, please cite it:

```bibtex
@misc{plessias2026eotts,
  title        = {{EO-TTS}: Test-Time Scaling for Earth Observation Generative Models},
  author       = {Plessias, George and Kakogeorgiou, Ioannis},
  year         = {2026},
  howpublished = {\url{https://github.com/Redmonkeycloud/eo-tts}},
  note         = {MSc thesis code, MSc in Artificial Intelligence, University of Piraeus and NCSR "Demokritos"}
}
```

GitHub's "Cite this repository" button gives the same reference ([CITATION.cff](CITATION.cff)).
Please also cite the TerraDiT work that this repository builds on:

```bibtex
@inproceedings{wei2026terraditomega,
  title     = {TerraDiT-{\Omega}: Unified Spatial Control for Satellite Image Synthesis with Any Geospatial Primitive},
  author    = {Wei, Brian and Sastry, Srikumar and Cher, Daniel and Xing, Eric and Jacobs, Nathan},
  booktitle = {European Conference on Computer Vision},
  year      = {2026}
}

@article{sastry2026terradit,
  title   = {TerraDiT: Point-Conditioned Diffusion Transformer for Satellite Image Synthesis},
  author  = {Sastry, Srikumar and Cher, Daniel and Wei, Brian and Dhakal, Aayush and Khanal, Subash and Gupta, Dev and Jacobs, Nathan},
  journal = {arXiv:2603.02172},
  year    = {2026}
}
```

## Status

| Stage | State |
| --- | --- |
| Paper-protocol baseline, TerraDiT-Ω-XL, Git-Rand | done: FID 9.81 vs 9.25 in the paper ([details](docs/baseline_reproduction.md)) |
| Experiment protocol for Best-of-N, fixed before any run | done ([protocol](docs/experiment_protocol.md)) |
| Pilot (Study 1), Ω-XL: Best-of-N on 2,000 Git-Rand tiles, N ∈ {1, 2, 4, 8, 16}, 2 verifiers | done: CLIP +0.0099 and KID-DINOv2 −9 % at N = 16 with GeoRSCLIP ([results](docs/bon_results.md)) |
| Pilot (Study 1), Ω-XL: Best-of-N on 500 Git-Spatial tiles (held-out region), with fp32 anchor | done: CLIP +0.0116 but KID-DINOv2 +37 %, guard fails ([results](docs/bon_results.md)) |
| Full Git-Spatial baseline | not run; Spatial is used as a held-out test set for search ([why](docs/experiment_protocol.md#anchors)) |
| Study 2 protocol: TerraDiT-Ω-B, all 14,932 Git-Rand tiles, N up to 16, FID as a primary endpoint | done, fixed before any run ([protocol v2](docs/experiment_protocol_v2.md)) |
| Study 2, anchor 1: paper-protocol baseline, TerraDiT-Ω-B, Git-Rand | done: FID 21.51 vs 21.97 in the paper's Ω-B ablation ([details](docs/baseline_reproduction.md#terradit-ω-b-on-git-rand-study-2-anchor-1)) |
| Study 2, Ω-B: Best-of-N on S500 and R2000, 3 primary verifiers + VLM verifier V3 | done ([results](docs/bon_v2_results.md#subsets-r2000-and-s500-interim-results)) |
| V3: VLM verifier (InternVL3-2B, P("yes")), chosen on real tiles | done: best caption recognition of all verifiers ([amendment 2](docs/experiment_protocol_v2.md)) |
| Study 2, Ω-B: Best-of-N on all 14,932 Git-Rand tiles (RFULL, 238,912 samples) | done: all 3 primary rules improve CLIP with FID unchanged; V3 lowers FID from 21.68 to 19.21 at N = 16 ([results](docs/bon_v2_results.md)) |
| Study 3 protocol: VLM prompts (4 variants) and VLMs below 1B parameters; zero-order search | part A fixed before any run; part B fixed by amendment 1 before any part B sample ([protocol v3](docs/experiment_protocol_v3.md)) |
| Study 3, part A: 4 VLMs × 4 prompt variants, on the Study 2 samples (no new generation) | done: P1 stays best; InternVL3-1B keeps ~90 % of V3's gain, SmolVLM2 ≤ 27 % ([results](docs/study3_results.md)) |
| Study 3, part A, amendment 2 (exploratory): all 16 model × prompt rules, S500, R2000 and RFULL | done: none beats V3; the model matters far more than the question; A1 picks each model's best question ([results](docs/study3_results.md#every-model-with-every-prompt-amendment-2-exploratory)) |
| Study 3, part B: zero-order search vs Best-of-N at equal NFE (V3 in the loop, λ tuned on 200 held-out tiles), S500, R2000 and RFULL | code ready, running (`scripts/26_run_zo.py`) |

## Baseline results

TerraDiT-Ω-XL and TerraDiT-Ω-B re-run with the authors' code and weights on the full Git-Rand
split (14,932 tiles, 100 Euler steps, no guidance, batch 32, seed 42, fp32, RTX 3060):

| Metric | Ω-XL ours | Ω-XL paper | Ω-B ours | Ω-B paper (ablation) |
| --- | --- | --- | --- | --- |
| FID ↓ | 9.81 | 9.25 | 21.51 | 21.97 |
| LPIPS ↓ | 0.3401 | 0.3438 | 0.3394 | not reported |
| SSIM ↑ | 0.2669 | 0.2665 | 0.2636 | 0.2632 |
| CLIP score (cosine) ↑ | 0.2882 | 0.2812 | 0.2828 | 0.2759 |
| KID ×10³ ↓ | 3.98 ± 0.41 | not reported | 12.16 ± 1.15 | not reported |
| Generation time | 48.3 h (11.6 s/image) | – | 15.8 h (3.81 s/image) | – |

The per-image metrics match the paper for both models. FID is 6 % higher than the paper for
Ω-XL and 2 % lower for Ω-B, and our CLIP score is 0.007 higher for both, which points to the
evaluation code rather than the samples. The Ω-B paper values come from the paper's ablation
(Table 3): it does not name the split or give LPIPS, so they are a plausibility check, not a
reproduction target. What each metric measures, what the paper leaves unstated, and the likely
reasons for the gaps are in [docs/baseline_reproduction.md](docs/baseline_reproduction.md).
Raw output: [results/baseline/omega_xl_random_omega.json](results/baseline/omega_xl_random_omega.json),
[results/baseline/omega_base_random_omega.json](results/baseline/omega_base_random_omega.json).
Each Best-of-N study is compared against the re-run of its own base model.

## Best-of-N results, Study 2: TerraDiT-Ω-B on all of Git-Rand (RFULL), R2000 and S500

Metric values for each verifier at N = 16 (the best of 16 samples per tile), next to the two
N = 1 references: sample 0 (the registered reference) and the average single draw (amendment 3;
sample 0 turned out to be the poorest of the 16 draws on FID with Ω-B). RFULL is the main set;
its FID is on the full split and comparable with the baseline above. FID on 2,000 or 500 images
is biased upward, so compare FID only within a table. Differences with 95 % CIs and
significance: [docs/bon_v2_results.md](docs/bon_v2_results.md). V3 (VLM verifier) and V1+V3 are
secondary rules, fixed before RFULL.

![Metric values vs N for every verifier, S500, R2000 and RFULL](docs/assets/bon_v2_scaling.png)

![Caption agreement vs realism at N = 16](docs/assets/bon_v2_tradeoff.png)

### RFULL (all 14,932 Git-Rand tiles, 238,912 samples)

| Selection | CLIP ↑ | LPIPS ↓ | SSIM ↑ | FID ↓ | KID-Inception ×10³ ↓ | KID-DINOv2 ×10³ ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 paper-protocol baseline (anchor 1; KID on 1,000-image subsets) | 0.2828 | 0.3394 | 0.2636 | 21.51 | 12.16 | – |
| N = 1: sample 0 (registered reference) | 0.2827 | 0.3391 | 0.2635 | 21.90 | 12.44 | 1171.5 |
| N = 1: average single draw (amendment 3) | 0.2828 | 0.3394 | 0.2634 | 21.68 | 12.23 | 1178.3 |
| N = 16: V1 RemoteCLIP | 0.2855 | 0.3413 | 0.2516 | 21.97 | 12.28 | 1125.6 |
| N = 16: V2 GeoRSCLIP | 0.2941 | 0.3407 | 0.2528 | 21.49 | 11.86 | 1100.5 |
| N = 16: V1+V2 | 0.2920 | 0.3404 | 0.2505 | 21.59 | 12.02 | 1101.0 |
| N = 16: V3 VLM (secondary) | 0.2891 | 0.3384 | 0.2590 | **19.21** | **10.06** | **1017.7** |
| N = 16: V1+V3 (secondary) | 0.2890 | 0.3391 | 0.2545 | 20.14 | 10.81 | 1020.2 |
| N = 16: oracle (upper bound, picks by the evaluator itself) | 0.3127 | 0.2998 | 0.3111 | – | – | – |

FID at every N (NFE per tile = 100 · N; the 16 single draws: 21.46 to 21.90, mean 21.68):

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 21.90 | 21.42 | 21.43 | 21.60 | 21.97 |
| V2 GeoRSCLIP | 21.90 | 21.31 | 21.33 | 21.29 | 21.49 |
| V1+V2 | 21.90 | 21.31 | 21.39 | 21.44 | 21.59 |
| V3 VLM (secondary) | 21.90 | 20.70 | 20.02 | 19.52 | 19.21 |
| V1+V3 (secondary) | 21.90 | 20.71 | 20.27 | 20.04 | 20.14 |

CLIP score at every N:

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 0.2827 | 0.2842 | 0.2848 | 0.2852 | 0.2855 |
| V2 GeoRSCLIP | 0.2827 | 0.2870 | 0.2901 | 0.2923 | 0.2941 |
| V1+V2 | 0.2827 | 0.2870 | 0.2891 | 0.2906 | 0.2920 |
| V3 VLM (secondary) | 0.2827 | 0.2853 | 0.2869 | 0.2881 | 0.2891 |
| V1+V3 (secondary) | 0.2827 | 0.2853 | 0.2867 | 0.2881 | 0.2890 |

### R2000 (2,000 Git-Rand tiles)

| Selection | CLIP ↑ | LPIPS ↓ | SSIM ↑ | FID ↓ | KID-Inception ×10³ ↓ | KID-DINOv2 ×10³ ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| N = 1: sample 0 (registered reference) | 0.2833 | 0.3378 | 0.2613 | 40.47 | 12.67 | 1182.3 |
| N = 1: average single draw (amendment 3) | 0.2834 | 0.3383 | 0.2603 | 39.70 | 11.84 | 1188.2 |
| N = 16: V1 RemoteCLIP | 0.2861 | 0.3405 | 0.2483 | 39.86 | 12.10 | 1137.5 |
| N = 16: V2 GeoRSCLIP | 0.2946 | 0.3389 | 0.2507 | 38.64 | 11.22 | 1093.9 |
| N = 16: V1+V2 | 0.2921 | 0.3385 | 0.2476 | 39.19 | 11.29 | 1101.4 |
| N = 16: V3 VLM (secondary) | 0.2897 | 0.3367 | 0.2566 | 36.94 | 9.53 | 1024.3 |
| N = 16: V1+V3 (secondary) | 0.2887 | 0.3381 | 0.2524 | 38.12 | 10.48 | 1033.0 |
| N = 16: oracle (upper bound, picks by the evaluator itself) | 0.3132 | 0.2992 | 0.3074 | – | – | – |

FID at every N (the 16 single draws: 39.17 to 40.47, mean 39.70):

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 40.47 | 39.49 | 39.82 | 39.70 | 39.86 |
| V2 GeoRSCLIP | 40.47 | 39.10 | 39.07 | 38.55 | 38.64 |
| V1+V2 | 40.47 | 39.10 | 39.22 | 39.13 | 39.19 |
| V3 VLM (secondary) | 40.47 | 38.94 | 37.87 | 37.27 | 36.94 |
| V1+V3 (secondary) | 40.47 | 38.94 | 38.19 | 37.94 | 38.12 |

### S500 (500 Git-Spatial tiles, held-out region)

| Selection | CLIP ↑ | LPIPS ↓ | SSIM ↑ | FID ↓ | KID-Inception ×10³ ↓ | KID-DINOv2 ×10³ ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| N = 1: sample 0 (registered reference) | 0.2758 | 0.3479 | 0.3339 | 73.17 | 15.64 | 1387.4 |
| N = 1: average single draw (amendment 3) | 0.2759 | 0.3479 | 0.3315 | 70.96 | 13.00 | 1312.1 |
| N = 16: V1 RemoteCLIP | 0.2804 | 0.3487 | 0.3109 | 70.20 | 12.43 | 1260.8 |
| N = 16: V2 GeoRSCLIP | 0.2909 | 0.3477 | 0.3185 | 71.25 | 16.04 | 1399.6 |
| N = 16: V1+V2 | 0.2878 | 0.3478 | 0.3101 | 70.20 | 14.07 | 1293.9 |
| N = 16: V3 VLM (secondary) | 0.2832 | 0.3427 | 0.3280 | 69.77 | 13.57 | 1212.4 |
| N = 16: V1+V3 (secondary) | 0.2831 | 0.3438 | 0.3176 | 69.81 | 13.25 | 1151.4 |
| N = 16: oracle (upper bound, picks by the evaluator itself) | 0.3077 | 0.3019 | 0.3926 | – | – | – |

FID at every N (the 16 single draws: 69.75 to 73.17, mean 70.96):

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 73.17 | 70.92 | 70.18 | 70.48 | 70.20 |
| V2 GeoRSCLIP | 73.17 | 71.29 | 71.07 | 70.00 | 71.25 |
| V1+V2 | 73.17 | 71.29 | 71.28 | 70.42 | 70.20 |
| V3 VLM (secondary) | 73.17 | 72.81 | 69.98 | 70.74 | 69.77 |
| V1+V3 (secondary) | 73.17 | 72.81 | 70.79 | 69.86 | 69.81 |

What each verifier picks, on tiles drawn at random (real image, sample 0, and the best of 16
by V1, V2 and V3):

![Examples, RFULL](docs/assets/bon_v2_examples_RFULL.png)

![Examples, R2000](docs/assets/bon_v2_examples_R2000.png)

![Examples, S500](docs/assets/bon_v2_examples_S500.png)

### Compute: NFE

Every sample is generated with the authors' Euler sampler, **100 steps, no classifier-free
guidance** (as in the paper), so one denoiser forward pass per step: **100 NFE per sample**.
Best-of-N costs **100 · N NFE per tile**, plus N VAE decodes and N verifier calls:

| N (candidates per tile) | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| NFE per tile (denoiser forward passes) | 100 | 200 | 400 | 800 | 1,600 |
| VAE decodes per tile | 1 | 2 | 4 | 8 | 16 |
| Verifier calls per tile | – | 2 | 4 | 8 | 16 |
| Generation time per tile, Ω-B, bf16, RTX 3060 (measured 2.86 s per image) | 2.9 s | 5.7 s | 11.4 s | 22.9 s | 45.7 s |

Measured verifier cost: V3 (InternVL3-2B) scores the 16 samples of a tile in 1.5 s, about
0.09 s per image, 3 % of the generation time; V1 and V2 are single CLIP forward passes. The
search algorithms of the next stage (Rollover Budget Forcing, zero-order search, search over
paths) will be compared with Best-of-N at equal NFE.

### Registered primary endpoints (N = 16 vs sample 0)

| Set | Verifier | CLIP gain | FID change | Guard (KID-DINOv2) | Verdict |
| --- | --- | --- | --- | --- | --- |
| RFULL | V1 RemoteCLIP | significant | not significant | pass | improvement |
| RFULL | V2 GeoRSCLIP | significant | not significant | pass | improvement |
| RFULL | V1+V2 | significant | not significant | pass | improvement |
| R2000 | V1 RemoteCLIP | significant | not significant | pass | improvement |
| R2000 | V2 GeoRSCLIP | significant | significant decrease | pass | improvement |
| R2000 | V1+V2 | significant | significant decrease | pass | improvement |
| S500 | V1 RemoteCLIP | significant | not significant | pass | improvement |
| S500 | V2 GeoRSCLIP | significant | not significant | **fail** | not an improvement |
| S500 | V1+V2 | significant | not significant | pass | improvement |

In short: every verifier raises the CLIP score on every set, V2 the most (+0.0114 on RFULL).
By the registered reading all three primary rules are improvements on RFULL, but none lowers
FID significantly; the CLIP-based verifiers help FID only at small N and drift back by N = 16.
The VLM verifier V3 is the one that makes images more realistic: on RFULL its FID falls with
every doubling of N to 19.21 at N = 16, against 21.68 for the average single draw (−11 %),
with KID-Inception −18 % and KID-DINOv2 −14 %, and it keeps SSIM and LPIPS closest to the
unselected samples. On the held-out region S500, V2 makes images less realistic, as Ω-XL did in
the pilot. The stop rule triggered narrowly on RFULL (FID 0.39 against a threshold of 0.38),
again because sample 0 is the poorest draw; see report 2 in the protocol.
Tables are generated from `results/bon_v2/*.json` by `scripts/15_tables_v2.py`, figures by
`scripts/16_plot_v2.py` and `scripts/17_examples_v2.py`.

## Best-of-N results (pilot, Study 1: TerraDiT-Ω-XL on subsets)

![Best-of-N scaling on Git-Rand and Git-Spatial](docs/assets/bon_scaling.png)

On Git-Rand, picking the best of 16 samples with GeoRSCLIP raises the CLIP score by +0.0099 and
improves realism in DINOv2 feature space (KID −9 %). On the geographically held-out Git-Spatial
region, the CLIP gain is the same but realism drops (KID-DINOv2 +37 %), which the pre-registered
guard counts as a failure. Full analysis, anchors and caveats:
[docs/bon_results.md](docs/bon_results.md).

FID was added after the pilot results as an exploratory analysis (not a pre-registered
endpoint). FID at 2,000 or 500 images is biased upward, so these values are comparable only
within a set, not with the full-split values above:

| Set / verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | Δ N=16 − N=1 [95 % CI] |
| --- | --- | --- | --- | --- | --- | --- |
| R2000 / V1 RemoteCLIP | 29.38 | 28.99 | 29.33 | 28.86 | 28.79 | −0.59 [−1.41, +0.03] |
| R2000 / V2 GeoRSCLIP | 29.38 | 29.05 | 29.05 | 29.41 | 29.90 | +0.51 [−0.58, +1.26] |
| R2000 / V1+V2 | 29.38 | 29.05 | 28.90 | 28.66 | 29.45 | +0.06 [−1.01, +0.77] |
| S500 / V1 RemoteCLIP | 68.83 | 68.28 | 66.29 | 66.66 | 66.73 | −2.10 [−5.57, +1.74] |
| S500 / V2 GeoRSCLIP | 68.83 | 68.15 | 66.55 | 67.48 | 68.80 | −0.03 [−3.60, +3.77] |
| S500 / V1+V2 | 68.83 | 68.15 | 66.67 | 66.52 | 66.81 | −2.02 [−6.14, +1.09] |

N = 1 is the same sample for every verifier. CIs were computed for the N = 16 comparison only
(100 tile resamples). No FID change is distinguishable from zero at these sizes, and the values
do not move steadily with N. Study 2 therefore runs on all 14,932
Git-Rand tiles, with FID as a primary endpoint ([protocol v2](docs/experiment_protocol_v2.md)).
Raw output: [results/bon/exploratory_fid.json](results/bon/exploratory_fid.json).

## Reproducing the paper baseline

The baseline calls TerraDiT's own `generate.py` and `eval/metrics.py` in-process. The only
substitution is where imagery comes from: instead of downloading all of Git-10M (394 GB,
787 shards), `Git10MSubset` keeps exactly the rows a test split uses, checked against the
split metadata by `img_name`, so pixels and captions are byte-identical.

| Split | Tiles | Git-10M shards needed | Download |
| --- | --- | --- | --- |
| random | 14,932 | 151 of 787 | 29.3 GB |
| spatial | 14,387 | 2 of 787 | 0.3 GB |

Shards are fetched one at a time and deleted after extraction; the stored subset is ~0.2 GB per split.

Paper targets (TerraDiT-Ω-XL, condition Ω, from Table 1 and Table S3 of [arXiv:2606.31029](https://arxiv.org/abs/2606.31029)) are in
`configs/paper_targets.json`; every result file stores them next to our numbers.

| Split | FID ↓ | LPIPS ↓ | SSIM ↑ | CLIP (cos) ↑ |
| --- | --- | --- | --- | --- |
| random | 9.25 | 0.3438 | 0.2665 | 0.2812 |
| spatial | 17.54 | 0.3614 | 0.3421 | 0.2761 |

Differences between the paper's stated protocol and the released code, recorded in each result:

- **Batch size:** the paper says 32, the repo defaults to 16. Noise is drawn per batch, so
  this changes individual samples, not the distribution. Use `--batch-size 32` if it fits.
- **Seed:** not reported in the paper; we use the repo default, 42.
- **CLIP:** the repo's `metrics.py` reports the CLIP logit (cosine × 100); the paper reports
  cosine. Results carry both `clip_score` and `clip_cos`.
- **sFID:** in the paper, not computed by the repo; not reported here.
- **KID:** not in the paper; added because it is unbiased on small subsets (Best-of-N).

## Study 3, part A: VLM prompts and VLMs below 1B

Four VLM verifiers asked four ways (P1 = the VQAScore question used by V3; P2 = names a
satellite image; P3 = one question per caption sentence; P4 = log-odds of yes over no), as
Best-of-N verifiers on the Study 2 samples ([protocol v3](docs/experiment_protocol_v3.md),
[results](docs/study3_results.md), every value in
[results/study3/tables.md](results/study3/tables.md)).

RFULL (all 14,932 Git-Rand tiles), N = 16 (average single draw: CLIP 0.2828, FID 21.68,
KID-DINOv2 ×10³ 1178.3). The first column is the share of wrong captions a verifier ranks above
the right one on real tiles (stage A1; lower is better):

| Verifier | Parameters | Real tiles ↓ | CLIP ↑ | FID ↓ | KID-Inception ×10³ ↓ | KID-DINOv2 ×10³ ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| InternVL3-2B, P1 (= V3) | 2.1B | 0.022 | **0.2891** | **19.21** | **10.06** | 1017.7 |
| InternVL3-2B, P2 | 2.1B | 0.024 | 0.2888 | 19.31 | 10.09 | 1021.0 |
| InternVL3-2B, P3 | 2.1B | 0.034 | 0.2877 | 19.93 | 10.67 | 1056.7 |
| InternVL3-2B, P4 | 2.1B | 0.022 | **0.2891** | **19.21** | **10.06** | **1017.1** |
| InternVL3-1B, P1 | 0.94B | 0.047 | 0.2883 | 19.45 | 10.33 | 1028.4 |
| InternVL3-1B, P4 | 0.94B | 0.047 | 0.2883 | 19.42 | 10.28 | 1031.7 |
| SmolVLM2-500M, P1 | 0.51B | 0.324 | 0.2834 | 21.67 | 12.01 | 1160.5 |
| SmolVLM2-500M, P3 | 0.51B | 0.228 | 0.2841 | 21.01 | 11.56 | 1128.0 |
| SmolVLM2-256M, P1 | 0.26B | 0.465 | 0.2826 | 21.26 | 11.65 | 1177.1 |
| SmolVLM2-256M, P3 | 0.26B | 0.359 | 0.2833 | 21.23 | 11.71 | 1104.6 |

- **Prompt:** no wording beats P1. P4 selects the same images. P2 loses a little CLIP
  agreement (−0.0003, significant) for the same FID. Asking one sentence at a time (P3) is
  significantly worse: FID +0.73 and CLIP −0.0014 against V3.
- **Size:** InternVL3-1B keeps about 90 % of V3's FID gain and is not significantly worse on FID,
  though slightly worse on CLIP (−0.0008). The SmolVLM2 models keep at most 27 % of the FID gain
  and 21 % of the CLIP gain, and are significantly worse than V3 on every metric.
- **Real tiles:** the test on real tiles, which uses no generated image, separates the good
  verifiers (InternVL, share 0.02–0.05) from the poor ones (SmolVLM2, 0.23–0.47).
- **All 16 model × prompt rules** (amendment 2, exploratory): none beats V3. Changing the
  question moves FID by under 0.8; changing InternVL for SmolVLM2 costs about 2. The test on real
  tiles picks each model's best question.
- **Cost:** smaller is not cheaper here. SmolVLM2 takes 0.17 s per image against 0.12 s for
  InternVL3-2B; only InternVL3-1B is both faster (0.10 s) and nearly as good.

![FID and CLIP score against N for every rule](docs/assets/study3_scaling.png)

## Setup (Windows 11, NVIDIA GPU)

```powershell
git clone --recursive https://github.com/Redmonkeycloud/eo-tts.git
cd eo-tts
conda create -n eotts python=3.11 -y
conda activate eotts
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e "third_party/TerraDiT[eval]"
pip install -e ".[dev]"
huggingface-cli login            # optional, avoids Hub rate limits on the 29 GB download
python scripts/00_check_env.py
```

If you cloned without `--recursive`: `git submodule update --init`.

## Run order

```powershell
python scripts/01_download_assets.py                        # omega_xl weights + test split files (~2.5 GB)
python scripts/02_build_git10m_subset.py --split spatial    # ~0.3 GB, about a minute
python scripts/03_benchmark.py                              # speed, VRAM, fp32 vs bf16 (~10 min)
python scripts/04_run_baseline.py --split spatial --limit 64   # smoke test
python scripts/02_build_git10m_subset.py --split random     # ~29 GB download, resumable
python scripts/04_run_baseline.py --split random            # the paper number (long run, resumable)
python scripts/04_run_baseline.py --split spatial
```

Generation resumes from the images already on disk, so an interrupted run is restarted with
the same command. Results land in `runs/baseline/<run>/results.json`.

## Best-of-N run order

Fixed in advance by [docs/experiment_protocol.md](docs/experiment_protocol.md). GPU hours are on an RTX 3060.

```powershell
python scripts/05_generate_bon.py --set S500 --limit-tiles 2        # smoke test, a few minutes
python scripts/05_generate_bon.py --set R2000                       # 32,000 samples, bf16, ~56 h
python scripts/05_generate_bon.py --set S500                        # 8,000 samples, bf16, ~14 h
python scripts/05_generate_bon.py --set S500 --anchor-fp32          # sample 0 in fp32, same noise, ~1.6 h
python scripts/06_score_bon.py --run R2000
python scripts/06_score_bon.py --run S500
python scripts/06_score_bon.py --run S500_fp32_k0
python scripts/06_score_bon.py --run R2000_baseline_fp32            # the fp32 baseline images on R2000 (anchors 1-2)
python scripts/07_analyze_bon.py                                    # -> results/bon/report.md
python scripts/08_plot_bon.py                                       # -> docs/assets/bon_scaling.png
```

Study 2 ([protocol v2](docs/experiment_protocol_v2.md)): TerraDiT-Ω-B on all of Git-Rand.

```powershell
python scripts/01_download_assets.py --models omega_base
python scripts/04_run_baseline.py --model omega_base --split random --batch-size 32   # anchor 1, fp32, ~16 h
# Best-of-N generation, in the order of amendment 1
python scripts/05_generate_bon.py --set S500 --model omega_base                         # 8,000 samples, ~6 h
python scripts/05_generate_bon.py --set S500 --model omega_base --anchor-fp32           # same-noise anchor, ~0.5 h
python scripts/05_generate_bon.py --set R2000 --model omega_base                        # 32,000 samples, ~24 h
python scripts/05_generate_bon.py --set R2000 --model omega_base --anchor-fp32 --anchor-tiles 500
python scripts/05_generate_bon.py --set RFULL --model omega_base --reuse-from runs/bon/R2000_omega_base   # ~156 h
# scoring
python scripts/06_score_bon.py --run S500_omega_base
python scripts/06_score_bon.py --run S500_omega_base_fp32_k0
python scripts/06_score_bon.py --run R2000_omega_base
python scripts/06_score_bon.py --run R2000_omega_base_fp32_k0
python scripts/06_score_bon.py --run R2000_omega_base_baseline_fp32                     # anchor 2 on R2000
python scripts/06_score_bon.py --run RFULL_omega_base
python scripts/06_score_bon.py --run RFULL_omega_base_baseline_fp32                     # anchor 2 on RFULL
# V3 (VLM verifier, amendment 2): choose on real tiles, then score the samples
python scripts/12_vlm_validity.py                                                        # -> results/bon_v2/vlm_validity.md
python scripts/06_score_bon.py --run S500_omega_base --components none --vlm v3_internvl3_2b
python scripts/06_score_bon.py --run R2000_omega_base --components none --vlm v3_internvl3_2b
python scripts/06_score_bon.py --run RFULL_omega_base --components none --vlm v3_internvl3_2b
# analysis (add --v3 v3_internvl3_2b for the secondary V3 rules)
python scripts/10_analyze_v2.py --check-gpu-kid                                          # GPU KID vs the pilot numbers
python scripts/10_analyze_v2.py --set S500 --v3 v3_internvl3_2b                          # -> results/bon_v2/report_S500.md
python scripts/10_analyze_v2.py --set R2000 --v3 v3_internvl3_2b
python scripts/10_analyze_v2.py --set RFULL --v3 v3_internvl3_2b                         # ~10 h, FID bootstrap on the CPU
# tables and figures
python scripts/15_tables_v2.py                                                           # -> results/bon_v2/tables.md
python scripts/16_plot_v2.py                                                             # -> docs/assets/bon_v2_scaling.png, bon_v2_tradeoff.png
python scripts/17_examples_v2.py --set S500 R2000 RFULL                                  # -> docs/assets/bon_v2_examples_<set>.png
```

Every step resumes after an interruption. Each sample has its own seed, derived from
(split, tile, sample index), so a sample is identical however and whenever it is generated.

Study 3, part A ([protocol v3](docs/experiment_protocol_v3.md)): VLM prompt variants and VLMs
below 1B parameters, on the Study 2 samples. One command runs every step in order and resumes
after any interruption (run it again); about 3 to 4 days on an RTX 3060:

```powershell
pip install num2words                                   # needed by the SmolVLM processor
python scripts/22_run_study3.py --dry-run               # the steps, without running them
python scripts/22_run_study3.py                         # -> results/study3/ (validity, <set>.json, report_<set>.md)
```

## Layout

```
CITATION.cff                    how to cite this repository (GitHub "Cite this repository")
LICENSE, NOTICE                 Apache-2.0 for the code; what covers docs, results and figures
configs/paper_targets.json      paper numbers we compare against
docs/baseline_reproduction.md   baseline results, metric definitions, gap analysis
docs/experiment_protocol.md     Best-of-N questions, tiles, verifiers, endpoints, statistics (pre-registered)
docs/bon_results.md             Best-of-N results, anchors, interpretation, caveats (pilot, Study 1)
docs/experiment_protocol_v2.md  Study 2: Ω-B on all of Git-Rand, FID + CLIP primary (pre-registered)
docs/bon_v2_results.md          Study 2 results (RFULL, R2000, S500), checks, caveats
docs/experiment_protocol_v3.md  Study 3: VLM prompts and sizes (part A), zero-order search (part B)
configs/subsets/                fixed evaluation tile lists and their representativeness statistics
eotts/data/subsets.py           how the subsets are drawn and checked
eotts/bon/                      Best-of-N: sets and seeds, generation, selection rules, analysis, report
eotts/scoring/                  verifiers (V1, V2, VLMs) and evaluators (E1-E5)
eotts/study3/                   Study 3: prompt variants, scoring plan, analysis
eotts/stats/                    KID from features, paired bootstrap, Holm
results/                        result files of finished runs (images stay local)
eotts/data/git10m_subset.py     exact local subset of Git-10M (shard math, verify, read)
eotts/baselines/                paper-protocol baseline runner
eotts/eval/kid.py               KID (extra metric for small subsets)
eotts/provenance.py             code versions, environment, GPU, written into every result
scripts/00..22                  the steps above, in order
third_party/TerraDiT            upstream code, pinned, unmodified
tests/                          subset builder, statistics and selection tests (no GPU, no network)
```

## License

- **Code** (`eotts/`, `scripts/`, `tests/`, `configs/`): [Apache License 2.0](LICENSE).
- **Documentation, protocols and numerical results** (`README.md`, `docs/*.md`, `results/`):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); please cite as above.
- **Figures** (`docs/assets/`): not covered by either. They contain real Git-10M tiles
  (CC BY-NC-ND 4.0) and images generated with the TerraDiT weights (CC BY-NC 4.0), so they are
  for non-commercial use only, with attribution.
- **Not distributed here, under their own licenses:** TerraDiT code (Apache-2.0, submodule),
  TerraDiT weights (CC BY-NC 4.0), TerraDiT derived data (ODbL) and Git-10M imagery
  (CC BY-NC-ND 4.0), all downloaded from their original repositories. Because the weights and
  the imagery are non-commercial, the experiments here are non-commercial research.

Details: [NOTICE](NOTICE).
