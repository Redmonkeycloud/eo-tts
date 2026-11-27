# Study 2 results: TerraDiT-Ω-B on all of Git-Rand (RFULL), R2000 and S500

Results of Study 2 ([experiment_protocol_v2.md](experiment_protocol_v2.md), amendments 1–3,
reports 1–2). The main set is RFULL, all 14,932 Git-Rand tiles with 16 samples each (238,912
samples); R2000 and S500 were run first (amendment 1). Raw numbers:
[`results/bon_v2/`](../results/bon_v2/) (`report_<set>.md` holds every cell with its CI,
`tables.md` the values).

**In short (RFULL).** Every verifier raises the CLIP score significantly; by the registered
reading all three primary rules (V1, V2, V1+V2) are improvements: CLIP up, FID not
significantly changed, KID-DINOv2 guard passed. None of the three lowers FID significantly
after Holm. The VLM verifier V3 (InternVL3-2B, P("yes"), secondary, fixed before RFULL) is the
only one that clearly improves realism: at N = 16, FID 19.21 against 21.68 for the average
single draw (−11 %), KID-Inception −18 %, KID-DINOv2 −14 %, falling with every doubling of N,
while keeping fidelity to the real image best. V2 (GeoRSCLIP) gives the largest CLIP gain
(+0.0114, about twice V3's) with a small realism gain; V1 (RemoteCLIP) gives a small CLIP gain
(+0.0028) and, past N = 4, slowly loses on FID. The subsets agree with RFULL; on the held-out
region S500, V2 makes images less realistic, as Ω-XL did in the pilot.

## Setup

| | |
| --- | --- |
| Model | TerraDiT-Ω-B (released weights), 100 Euler steps, no guidance, bf16 |
| Sets | RFULL: all 14,932 Git-Rand tiles (main set). R2000: its first 2,000 tiles, same seeds (RFULL reuses these samples). S500: 500 Git-Spatial tiles (held-out region). R2000 and S500 have the tiles and seeds of the pilot |
| Samples | 16 per tile, independent seeds; Best-of-N picks one of samples 0 … N−1, N ∈ {1, 2, 4, 8, 16} |
| Compute | 100 Euler steps, CFG 0: 100 NFE per sample, 100 · N NFE per tile (see Compute below) |
| Primary verifiers | V1 RemoteCLIP ViT-B/32, V2 GeoRSCLIP ViT-L/14, V1+V2 rank average |
| Secondary verifiers | V3 InternVL3-2B, P("yes") to "Does this figure show {caption}?" (amendment 2); V1+V3 rank average |
| Evaluators | CLIP ViT-L/14 score, LPIPS and SSIM vs the tile's real image, FID, KID-Inception, KID-DINOv2 |
| Statistics | 95 % paired tile bootstrap (10,000 resamples per-image metrics, 1,000 FID/KID); Holm over CLIP and FID × 3 primary rules per set |

FID on 500 or 2,000 images is biased upward. Compare FID values only within a set; only RFULL
FID is comparable with the full-split baseline (21.51) and the paper.

## Checks on the measurement

| Check | Result |
| --- | --- |
| KID on GPU (float32) vs the float64 pilot numbers | worst deviation 0.025 % of a CI width (threshold 1 %): pass |
| bf16 vs fp32, same noise (anchor 3) | PSNR 51.0 dB (S500), 47.1 dB (R2000); CLIP, LPIPS, SSIM differ by ≤ 0.0004 |
| BoN sample 0 vs fp32 baseline, different noise (anchor 2, R2000) | CLIP, LPIPS, SSIM equal; FID 40.47 vs 39.35: **stop rule triggered** (report 1) |
| bf16 vs fp32, same noise (anchor 3, RFULL: its first 500 tiles) | PSNR 47.1 dB; CLIP, LPIPS, SSIM differ by ≤ 0.0001 |
| BoN sample 0 vs fp32 baseline, different noise (anchor 2, RFULL) | CLIP, LPIPS, SSIM differ by ≤ 0.0002 (CIs include 0); FID 21.90 vs 21.51, Δ +0.39 [−0.02, +0.77] against a threshold of 0.38: **stop rule triggered, narrowly** (report 2) |
| Ω-B baseline vs the paper's Ω-B ablation (anchor 1) | FID 21.51 vs 21.97, SSIM 0.2636 vs 0.2632, CLIP 0.2828 vs 0.2759 |
| Interrupted generation (power cut 2026-11-21, then resumed) | every PNG written atomically; `11_check_samples.py`: 238,912 samples, 0 broken, 0 partial |

**Why the stop rule triggered.** The N = 1 reference is sample 0. Taking sample k of every tile
gives 16 independent draws of the whole set from the same model (post-hoc diagnostic,
`results/bon_v2/null_draws.md`):

| Run | FID over the 16 draws, mean ± SD | Range | FID of sample 0 |
| --- | --- | --- | --- |
| R2000, Ω-B | 39.70 ± 0.34 | 39.17 – 40.47 | **40.47** (highest) |
| S500, Ω-B | 70.96 ± 0.95 | 69.75 – 73.17 | **73.17** (highest) |
| RFULL, Ω-B | 21.68 ± 0.12 | 21.46 – 21.90 | **21.90** (highest) |
| R2000, Ω-XL (pilot) | 29.32 ± 0.28 | 28.75 – 29.69 | 29.38 (ordinary) |
| S500, Ω-XL (pilot) | 68.94 ± 0.87 | 67.72 – 70.80 | 68.83 (ordinary) |

The fp32 baseline (39.35 on R2000, 21.51 on RFULL) is an ordinary draw; sample 0 is not. Sample 0 is ordinary on every
per-image score, verifier score and simple image statistic (`results/bon_v2/sample0_check.md`),
and it reproduces under another batch layout and in fp32, so no defect in generation or scoring
was found. Because a single draw is a noisy reference for set-level metrics, amendment 3 adds
the **average single draw** as a second reference. For S500 and R2000 that reference is
post-hoc; for RFULL it was fixed before any RFULL sample beyond the R2000 tiles existed. On
RFULL the stop rule triggered by 0.007 FID for the same reason (report 2).

## Compute: NFE

Sampler: the authors' `euler_sampler`, 100 steps, CFG scale 0 (`heun=False`), so one forward
pass of the denoiser per step and no unconditional pass: **100 NFE per sample**. Best-of-N with
N candidates costs **100 · N NFE per tile** (the samples are independent; nothing is shared).

| N (candidates per tile) | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| NFE per tile (denoiser forward passes) | 100 | 200 | 400 | 800 | 1,600 |
| VAE decodes per tile | 1 | 2 | 4 | 8 | 16 |
| Verifier calls per tile | – | 2 | 4 | 8 | 16 |
| Generation time per tile, Ω-B, bf16, RTX 3060 (measured 2.86 s per image) | 2.9 s | 5.7 s | 11.4 s | 22.9 s | 45.7 s |

Not counted in NFE: N VAE decodes (inside the measured generation time) and N verifier calls.
Measured: generation 2.86 s per image (S500), 2.88 s (R2000), 2.95 s (RFULL, with CPU analysis
running alongside); V3 scoring 1.5 s per tile of 16 samples (about 0.09 s per image). NFE is the
budget unit for comparing search algorithms with Best-of-N in the next stage.

## Figures

![Metric values vs N for every verifier, S500, R2000 and RFULL](assets/bon_v2_scaling.png)

FID, CLIP score and KID-DINOv2 of the selected images as N grows (bands: 95 % CI of the change
from sample 0; dotted: the average single draw). Drawn by `scripts/16_plot_v2.py`.

![Caption agreement vs realism at N = 16](assets/bon_v2_tradeoff.png)

Each point is one verifier on one set at N = 16, against the average single draw: further right
is better caption agreement, further down is more realistic. V2 sits furthest right, V3 lowest.
On RFULL (diamonds) the CIs are small enough to separate the verifiers.

![Examples, RFULL](assets/bon_v2_examples_RFULL.png)

![Examples, R2000](assets/bon_v2_examples_R2000.png)

![Examples, S500](assets/bon_v2_examples_S500.png)

Tiles drawn at random (seed 2026) by `scripts/17_examples_v2.py`: the real image, sample 0 and
the best of 16 by V1, V2 and V3.

## Main result: RFULL (all 14,932 Git-Rand tiles)

238,912 samples, scored by all five rules. FID here is on the full split, so it is comparable
with the Ω-B baseline (21.51) and the paper's Ω-B ablation (21.97).

### Metric values at N = 16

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

### Registered primary endpoints (N = 16 vs sample 0)

| Verifier | Δ CLIP [95 % CI] | Δ FID [95 % CI] | Guard: Δ KID-DINOv2 ×10³ [95 % CI] (margin 117.1) | Verdict |
| --- | --- | --- | --- | --- |
| V1 RemoteCLIP | **+0.0028** [+0.0024, +0.0032] | +0.07 [−0.33, +0.45] | −45.9 [−61.1, −30.9]: pass | improvement |
| V2 GeoRSCLIP | **+0.0114** [+0.0110, +0.0118] | −0.41 [−0.83, −0.03] | −70.9 [−86.1, −55.6]: pass | improvement |
| V1+V2 | **+0.0093** [+0.0089, +0.0097] | −0.31 [−0.72, +0.05] | −70.4 [−85.6, −55.8]: pass | improvement |

Bold: significant after Holm over the six tests (CLIP p_Holm = 0.0006 for all three). FID:
p_Holm 0.81 (V1), 0.11 (V2; unadjusted p = 0.038), 0.18 (V1+V2), so no FID change is
significant. An improvement needs a significant CLIP gain, no significant FID increase and a
passed guard; all three rules meet it. Sample 0 is the highest-FID draw (report 2), so the FID
differences above start from a slightly poor reference; the next table uses the average draw.

### N = 16 vs the average single draw (amendment 3, fixed in advance for RFULL)

| Verifier | Δ CLIP | Δ FID | Δ KID-Inception ×10³ | Δ KID-DINOv2 ×10³ |
| --- | --- | --- | --- | --- |
| V1 RemoteCLIP | **+0.0027** [+0.0024, +0.0030] | +0.29 [−0.01, +0.54] | +0.05 [−0.16, +0.29] | **−52.7** [−63.1, −42.2] |
| V2 GeoRSCLIP | **+0.0114** [+0.0111, +0.0116] | −0.19 [−0.49, +0.06] | **−0.37** [−0.59, −0.15] | **−77.8** [−86.9, −67.4] |
| V1+V2 | **+0.0092** [+0.0090, +0.0095] | −0.10 [−0.42, +0.15] | −0.21 [−0.43, +0.03] | **−77.3** [−87.8, −66.7] |
| V3 VLM (secondary) | **+0.0063** [+0.0060, +0.0066] | **−2.48** [−2.75, −2.24] | **−2.17** [−2.36, −1.98] | **−160.6** [−170.8, −149.9] |
| V1+V3 (secondary) | **+0.0062** [+0.0059, +0.0065] | **−1.54** [−1.84, −1.30] | **−1.42** [−1.63, −1.22] | **−158.1** [−168.2, −147.4] |

Bold: the 95 % CI excludes 0 (secondary analysis, no multiplicity correction). Lower FID and
KID are better. Reference values: FID 21.68, KID-Inception 12.23 ×10³, KID-DINOv2 1,178 ×10³.

### Fidelity to the real image (N = 16 vs sample 0)

| Verifier | Δ LPIPS (lower is better) | Δ SSIM (higher is better) |
| --- | --- | --- |
| V1 RemoteCLIP | +0.0022 [+0.0016, +0.0028] | −0.0119 [−0.0126, −0.0111] |
| V2 GeoRSCLIP | +0.0015 [+0.0009, +0.0021] | −0.0107 [−0.0115, −0.0100] |
| V1+V2 | +0.0013 [+0.0007, +0.0018] | −0.0130 [−0.0138, −0.0123] |
| V3 VLM (secondary) | **−0.0007** [−0.0013, −0.0001] | **−0.0045** [−0.0053, −0.0038] |
| V1+V3 (secondary) | −0.0001 [−0.0006, +0.0005] | −0.0090 [−0.0098, −0.0083] |

Every verifier lowers SSIM; V3 loses the least (about 40 % of what the CLIP-based verifiers
lose) and is the only one that brings the images significantly closer to the real tile by
LPIPS.

### Metric values at every N

N = 1 is sample 0; NFE per tile is 100 · N. FID of the 16 single draws: 21.90, 21.46, 21.69,
21.63, 21.61, 21.53, 21.72, 21.51, 21.78, 21.73, 21.82, 21.79, 21.66, 21.71, 21.57, 21.81
(mean 21.68).

**FID ↓**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 21.90 | 21.42 | 21.43 | 21.60 | 21.97 |
| V2 GeoRSCLIP | 21.90 | 21.31 | 21.33 | 21.29 | 21.49 |
| V1+V2 | 21.90 | 21.31 | 21.39 | 21.44 | 21.59 |
| V3 VLM (secondary) | 21.90 | 20.70 | 20.02 | 19.52 | 19.21 |
| V1+V3 (secondary) | 21.90 | 20.71 | 20.27 | 20.04 | 20.14 |

**CLIP score ↑**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 0.2827 | 0.2842 | 0.2848 | 0.2852 | 0.2855 |
| V2 GeoRSCLIP | 0.2827 | 0.2870 | 0.2901 | 0.2923 | 0.2941 |
| V1+V2 | 0.2827 | 0.2870 | 0.2891 | 0.2906 | 0.2920 |
| V3 VLM (secondary) | 0.2827 | 0.2853 | 0.2869 | 0.2881 | 0.2891 |
| V1+V3 (secondary) | 0.2827 | 0.2853 | 0.2867 | 0.2881 | 0.2890 |

**KID-Inception ×10³ ↓**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 12.44 | 12.06 | 11.99 | 12.05 | 12.28 |
| V2 GeoRSCLIP | 12.44 | 11.96 | 11.93 | 11.83 | 11.86 |
| V1+V2 | 12.44 | 11.96 | 11.99 | 11.99 | 12.02 |
| V3 VLM (secondary) | 12.44 | 11.44 | 10.88 | 10.39 | 10.06 |
| V1+V3 (secondary) | 12.44 | 11.44 | 11.08 | 10.84 | 10.81 |

**KID-DINOv2 ×10³ ↓**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 1171.5 | 1144.4 | 1134.0 | 1120.5 | 1125.6 |
| V2 GeoRSCLIP | 1171.5 | 1138.0 | 1126.6 | 1105.4 | 1100.5 |
| V1+V2 | 1171.5 | 1138.0 | 1117.6 | 1102.4 | 1101.0 |
| V3 VLM (secondary) | 1171.5 | 1101.4 | 1061.4 | 1034.8 | 1017.7 |
| V1+V3 (secondary) | 1171.5 | 1101.4 | 1066.7 | 1040.3 | 1020.2 |

Verifier–evaluator agreement (within-tile Spearman with the CLIP evaluator): V1 0.11, V2 0.35,
V3 0.19. Verifier validity on the real RFULL tiles (share of other captions scored above the
tile's own; 0.5 = chance): V1 0.081, V2 0.032. At N = 16 every rule picks each sample index
882–1,016 times (933 expected): no position bias.


## Subsets: R2000 and S500 (interim results)

Run before RFULL (amendment 1). The R2000 tiles are the first 2,000 tiles of RFULL with the
same samples, so R2000 is not independent of RFULL; it also serves as the R2000-prefix
analysis of the protocol. For these two sets the average-draw reference is post-hoc.

### Metric values at N = 16

Generated from `results/bon_v2/<set>.json` by `scripts/15_tables_v2.py` (also written to
`results/bon_v2/tables.md`). The differences with CIs follow in Results 1–3.

**R2000 (2,000 Git-Rand tiles)**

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

**S500 (500 Git-Spatial tiles, held-out region)**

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

### Result 1: registered primary endpoints (N = 16 vs sample 0)

| Set | Verifier | Δ CLIP [95 % CI] | Δ FID [95 % CI] | Guard: Δ KID-DINOv2 ×10³ [95 % CI] (margin) | Verdict |
| --- | --- | --- | --- | --- | --- |
| R2000 | V1 | **+0.0028** [+0.0016, +0.0040] | −0.61 [−1.77, +0.41] | −44.8 [−87.7, −4.3] (118.2): pass | improvement |
| R2000 | V2 | **+0.0113** [+0.0102, +0.0124] | **−1.83** [−3.06, −0.93] | −88.4 [−135.2, −49.2]: pass | improvement |
| R2000 | V1+V2 | **+0.0088** [+0.0077, +0.0100] | **−1.28** [−2.46, −0.29] | −80.9 [−124.8, −39.6]: pass | improvement |
| S500 | V1 | **+0.0045** [+0.0020, +0.0071] | −2.97 [−5.30, +0.56] | −126.6 [−277.3, −1.9] (138.7): pass | improvement |
| S500 | V2 | **+0.0151** [+0.0127, +0.0175] | −1.91 [−5.13, +0.58] | +12.1 [−122.8, +141.7]: **fail** | not an improvement |
| S500 | V1+V2 | **+0.0119** [+0.0095, +0.0143] | −2.97 [−5.97, +0.07] | −93.5 [−231.8, +29.3]: pass | improvement |

Bold: significant after Holm (all CLIP p_Holm ≤ 0.0008; FID p_Holm 0.003 for V2 and 0.032 for
V1+V2 on R2000, ≥ 0.19 elsewhere). An improvement needs a significant CLIP gain, no
significant FID increase and a passed guard. On R2000 these FID differences are measured from
the unusually poor sample 0 (stop rule), so Result 2 is the more reliable reading of FID and KID.

### Result 2: N = 16 vs the average single draw (amendment 3)

| Set | Verifier | Δ CLIP | Δ FID | Δ KID-Inception ×10³ | Δ KID-DINOv2 ×10³ |
| --- | --- | --- | --- | --- | --- |
| R2000 | V1 | **+0.0027** [+0.0019, +0.0036] | +0.16 [−0.75, +0.86] | +0.25 [−0.40, +0.93] | **−50.7** [−78.9, −22.9] |
| R2000 | V2 | **+0.0112** [+0.0105, +0.0120] | **−1.06** [−2.04, −0.53] | −0.62 [−1.21, +0.05] | **−94.3** [−121.9, −67.0] |
| R2000 | V1+V2 | **+0.0088** [+0.0080, +0.0095] | −0.51 [−1.48, +0.13] | −0.55 [−1.18, +0.07] | **−86.8** [−114.5, −61.3] |
| R2000 | V3 (secondary) | **+0.0063** [+0.0056, +0.0070] | **−2.77** [−3.59, −2.08] | **−2.31** [−2.87, −1.71] | **−163.9** [−191.5, −138.5] |
| R2000 | V1+V3 (secondary) | **+0.0053** [+0.0046, +0.0061] | **−1.58** [−2.54, −1.00] | **−1.36** [−2.00, −0.75] | **−155.2** [−182.3, −128.7] |
| S500 | V1 | **+0.0045** [+0.0028, +0.0062] | −0.76 [−2.80, +1.41] | −0.57 [−1.91, +0.79] | −51.3 [−143.0, +45.1] |
| S500 | V2 | **+0.0150** [+0.0136, +0.0166] | +0.30 [−2.41, +1.62] | **+3.04** [+1.51, +4.68] (worse) | +87.5 [−12.0, +190.8] |
| S500 | V1+V2 | **+0.0119** [+0.0103, +0.0134] | −0.76 [−3.04, +0.98] | +1.07 [−0.32, +2.58] | −18.2 [−111.4, +69.8] |
| S500 | V3 (secondary) | **+0.0073** [+0.0056, +0.0090] | −1.19 [−3.49, +0.49] | +0.57 [−0.88, +1.93] | **−99.7** [−198.4, −9.1] |
| S500 | V1+V3 (secondary) | **+0.0072** [+0.0056, +0.0088] | −1.14 [−3.36, +0.34] | +0.25 [−1.08, +1.61] | **−160.7** [−255.3, −72.5] |

Bold: the 95 % CI excludes 0 (no multiplicity correction; secondary analysis). Lower FID and
KID are better. KID-DINOv2 of the average draw: 1,188 ×10³ on R2000, 1,312 ×10³ on S500.

### Result 3: fidelity to the real image (N = 16 vs sample 0)

| Set | Verifier | Δ LPIPS (lower is better) | Δ SSIM (higher is better) |
| --- | --- | --- | --- |
| R2000 | V1 | +0.0026 [+0.0010, +0.0043] | −0.0130 [−0.0150, −0.0110] |
| R2000 | V2 | +0.0011 [−0.0006, +0.0028] | −0.0106 [−0.0126, −0.0085] |
| R2000 | V1+V2 | +0.0006 [−0.0010, +0.0022] | −0.0137 [−0.0156, −0.0117] |
| R2000 | V3 | −0.0011 [−0.0028, +0.0005] | **−0.0047** [−0.0065, −0.0027] |
| R2000 | V1+V3 | +0.0003 [−0.0013, +0.0019] | −0.0088 [−0.0108, −0.0069] |
| S500 | V1 | +0.0008 [−0.0032, +0.0048] | −0.0230 [−0.0283, −0.0177] |
| S500 | V2 | −0.0002 [−0.0035, +0.0032] | −0.0154 [−0.0203, −0.0104] |
| S500 | V1+V2 | −0.0001 [−0.0039, +0.0036] | −0.0237 [−0.0288, −0.0186] |
| S500 | V3 | **−0.0052** [−0.0086, −0.0019] | **−0.0059** [−0.0109, −0.0009] |
| S500 | V1+V3 | **−0.0041** [−0.0076, −0.0006] | −0.0162 [−0.0211, −0.0111] |

Every verifier lowers SSIM: choosing for agreement with the caption is not choosing for
resemblance to the one real image. V3 loses the least SSIM on both sets and is the only
verifier that significantly improves LPIPS (on S500). Sample 0 is ordinary on LPIPS and SSIM,
so this table needs no second reference.

### Result 4: metric values at every N

N = 1 is sample 0. The average single draw is 39.70 FID on R2000 and 70.96 on S500.

**FID ↓, R2000**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 40.47 | 39.49 | 39.82 | 39.70 | 39.86 |
| V2 GeoRSCLIP | 40.47 | 39.10 | 39.07 | 38.55 | 38.64 |
| V1+V2 | 40.47 | 39.10 | 39.22 | 39.13 | 39.19 |
| V3 VLM (secondary) | 40.47 | 38.94 | 37.87 | 37.27 | 36.94 |
| V1+V3 (secondary) | 40.47 | 38.94 | 38.19 | 37.94 | 38.12 |

**FID ↓, S500**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 73.17 | 70.92 | 70.18 | 70.48 | 70.20 |
| V2 GeoRSCLIP | 73.17 | 71.29 | 71.07 | 70.00 | 71.25 |
| V1+V2 | 73.17 | 71.29 | 71.28 | 70.42 | 70.20 |
| V3 VLM (secondary) | 73.17 | 72.81 | 69.98 | 70.74 | 69.77 |
| V1+V3 (secondary) | 73.17 | 72.81 | 70.79 | 69.86 | 69.81 |

**CLIP score ↑, R2000**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 0.2833 | 0.2842 | 0.2856 | 0.2856 | 0.2861 |
| V2 GeoRSCLIP | 0.2833 | 0.2872 | 0.2906 | 0.2929 | 0.2946 |
| V1+V2 | 0.2833 | 0.2872 | 0.2898 | 0.2912 | 0.2921 |
| V3 VLM (secondary) | 0.2833 | 0.2859 | 0.2880 | 0.2887 | 0.2897 |
| V1+V3 (secondary) | 0.2833 | 0.2859 | 0.2876 | 0.2883 | 0.2887 |

**CLIP score ↑, S500**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 0.2758 | 0.2764 | 0.2790 | 0.2784 | 0.2804 |
| V2 GeoRSCLIP | 0.2758 | 0.2806 | 0.2841 | 0.2890 | 0.2909 |
| V1+V2 | 0.2758 | 0.2806 | 0.2832 | 0.2868 | 0.2878 |
| V3 VLM (secondary) | 0.2758 | 0.2782 | 0.2792 | 0.2815 | 0.2832 |
| V1+V3 (secondary) | 0.2758 | 0.2782 | 0.2806 | 0.2834 | 0.2831 |

**KID-DINOv2 ×10³ ↓, R2000**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 1182.3 | 1161.8 | 1134.7 | 1109.2 | 1137.5 |
| V2 GeoRSCLIP | 1182.3 | 1146.4 | 1135.3 | 1101.7 | 1093.9 |
| V1+V2 | 1182.3 | 1146.4 | 1127.2 | 1087.4 | 1101.4 |
| V3 VLM (secondary) | 1182.3 | 1119.3 | 1068.8 | 1054.9 | 1024.3 |
| V1+V3 (secondary) | 1182.3 | 1119.3 | 1072.8 | 1059.3 | 1033.0 |

**KID-DINOv2 ×10³ ↓, S500**

| Verifier | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- | --- |
| V1 RemoteCLIP | 1387.4 | 1365.7 | 1350.4 | 1281.5 | 1260.8 |
| V2 GeoRSCLIP | 1387.4 | 1354.8 | 1291.4 | 1367.6 | 1399.6 |
| V1+V2 | 1387.4 | 1354.8 | 1287.4 | 1308.4 | 1293.9 |
| V3 VLM (secondary) | 1387.4 | 1309.0 | 1205.7 | 1158.8 | 1212.4 |
| V1+V3 (secondary) | 1387.4 | 1309.0 | 1219.3 | 1197.7 | 1151.4 |

With two candidates, every rank average reduces to its tie-breaking verifier, so V1+V2 equals
V2 and V1+V3 equals V3 at N = 2.

### Result 5: how well each verifier recognises the right caption

On real tiles, the share of other captions that a verifier scores above the tile's own caption
(0 = own caption first, 0.5 = chance). V3 candidates: 500 R2000 tiles, own caption against 20
others (amendment 2).

| Verifier | R2000 (vs all set captions) | S500 (vs all set captions) | 500 R2000 tiles, 20 distractors | Own caption first |
| --- | --- | --- | --- | --- |
| V1 RemoteCLIP-B/32 | 0.084 | 0.198 | 0.086 | 46 % |
| V2 GeoRSCLIP-L/14 | 0.033 | 0.103 | 0.033 | 73 % |
| Qwen2.5-VL-3B (candidate) | – | – | 0.042 | 62 % |
| **V3 InternVL3-2B** | – | – | **0.022** | **77 %** |

Qwen3-VL-4B was a candidate but ran 30 times slower on the 12 GB GPU and was excluded before any
result of it was computed (deviation in amendment 2, part B).

## Reading the results

1. **Selection improves caption agreement with every verifier, on every set.** The CLIP gain
   grows with N for every rule, and on RFULL every N = 16 gain has a CI far from 0. V2 gives
   the largest gain (+0.0114 on RFULL). V2 and the CLIP evaluator are both ViT-L/14 CLIP models
   (within-tile Spearman 0.35), so part of that gain is shared ancestry; V3 is a different kind
   of model (0.19).
2. **Only the VLM verifier V3 clearly improves realism.** On RFULL its FID falls with every
   doubling of N (21.90 → 20.70 → 20.02 → 19.52 → 19.21), 2.48 below the average draw and 2.30
   below the fp32 baseline at N = 16, with KID-Inception (−18 %) and KID-DINOv2 (−14 %) falling
   too. It recognises the right caption best on real tiles (amendment 2) and costs the least
   fidelity to the real image. The R2000 result (FID −2.8 against the average draw) is confirmed
   with every reference fixed in advance. Its CLIP gain is about half of V2's.
3. **CLIP-based verifiers help realism only a little, and only at small N.** By FID, V1, V2 and
   V1+V2 are best at N = 2–8 and drift back at N = 16; V1 ends slightly above the average draw
   (+0.29 [−0.01, +0.54]). By KID-DINOv2 all three improve (−53 to −78 ×10³). Selecting harder
   for agreement with a CLIP model does not keep making images more realistic.
4. **The registered verdict is "improvement" for all three primary rules on RFULL**, but none
   lowers FID significantly after Holm. With V1, the supervisor's main interest, the gain is in
   caption agreement (+0.0028) and DINOv2 realism, not in FID.
5. **On the held-out region, V2 trades realism for caption agreement.** On S500, V2 raises
   KID-Inception significantly (+3.0 ×10³ against the average draw) and fails the registered
   guard, as Ω-XL did in the pilot. RFULL contains no held-out region, so this is not re-tested.
6. **Rank averages with V3 keep most of V3's realism gain** (V1+V3: FID −1.54, KID-DINOv2 −158
   ×10³ on RFULL) with the same CLIP gain as V3 alone.

## Caveats

- V3 and the average-draw reference are secondary. On RFULL both were fixed in advance
  (amendments 2 and 3); on S500 and R2000 the average-draw reference is post-hoc.
- The stop rule triggered on R2000 (report 1) and, by 0.007 FID, on RFULL (report 2), both
  times because sample 0, the registered N = 1 reference, is the poorest of the 16 draws on FID.
  Its cause is not known; no defect in generation or scoring was found.
- V3 scores images with a VLM whose training data may overlap with Git-10M; not checked (as
  for V1 and V2).
- FID on 500 and 2,000 images is biased and noisy: two independent draws of the same model
  differ by up to 1.3 FID on R2000 and 3.4 on S500 (0.33 at the 95th percentile on RFULL).
- One base model (Ω-B), one sampler setting (100 Euler steps, no guidance), one held-out region.

## Next

Search algorithms beyond Best-of-N, compared with it at equal NFE (Rollover Budget Forcing,
zero-order search, search over paths), with the verifier choice informed by these results.
