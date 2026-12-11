# Study 3 results, part A: how to ask the VLM, and how small it can be (interim)

Results of part A of [protocol v3](experiment_protocol_v3.md). Four VLM verifiers
(InternVL3-2B = V3 of Study 2, InternVL3-1B, SmolVLM2-500M, SmolVLM2-256M) and four ways of
asking them (P1–P4), applied as Best-of-N verifiers to the 16 samples per tile of Study 2.
TerraDiT-Ω-B; no new images were generated. **Interim:** stage A1 (real tiles), S500 and R2000
are complete; RFULL, the set the protocol's endpoints are read on, is being scored. Every
number, with its CI: [`results/study3/tables.md`](../results/study3/tables.md) and
`report_<set>.md`.

| Variant | Question | Score |
| --- | --- | --- |
| P1 | `Does this figure show "{caption}"? Please answer yes or no.` | P("Yes"), which is V3 for InternVL3-2B |
| P2 | `Does this satellite image show "{caption}"? ...` | P("Yes") |
| P3 | P1, asked about each sentence of the caption in turn | mean P("Yes") over the sentences |
| P4 | P1 | log P("Yes") − log P("No") |

**In short.**
- **Prompt:** on InternVL3-2B, no other wording beats P1. P4 selects the same images as P1.
  P2 is slightly worse, but not significantly. P3 (one sentence at a time) is significantly
  worse on R2000: FID +1.21 and CLIP −0.0017 against V3.
- **Size:** InternVL3-1B (0.94B) keeps most of V3's gain. On R2000 its FID is 2.3–2.5 below the
  average draw (V3: 2.8 below), and it does not differ significantly from V3 on FID. The two
  SmolVLM2 models (0.51B, 0.26B) barely help and are significantly worse than V3 on CLIP and FID.
- **Real tiles predict the result:** the ranking of the models on real tiles (stage A1) is
  their ranking as Best-of-N verifiers.

## Checks

- **V3 recomputed equals V3.** InternVL3-2B with P1, scored again in Study 3, picks exactly the
  sample that Study 2 V3 picked, on 100 % of tiles in S500 and R2000. Its scores are identical,
  with maximum |Δ| = 0. The A1 measurement also reproduces its Study 2 value (0.022).
- **SmolVLM answer token.** SmolVLM writes " Yes" with a leading space, so the score uses the
  token the model's own chat template writes. P("Yes") + P("No") is 0.95–0.99 for SmolVLM and
  1.00 for InternVL.
- **Guard.** The KID-DINOv2 guard (non-inferior to the average draw, 10 % margin) passes for
  every rule on both sets.

## Stage A1: real tiles (selection, no generated image used)

Share of 20 distractor captions scoring above the tile's own caption (0 = own first, 0.5 =
chance), on the first 500 R2000 tiles. Lower is better.

| Model | Parameters | P1 | P2 | P3 | P4 | Best | Own caption first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| InternVL3-2B (V3) | 2.1B | **0.022** | 0.024 | 0.034 | 0.022 | P1 | 77 % |
| InternVL3-1B | 0.94B | 0.047 | 0.048 | 0.062 | 0.047 | P4 | 66 % |
| SmolVLM2-500M | 0.51B | 0.324 | 0.328 | 0.228 | 0.323 | P3 | 23 % |
| SmolVLM2-256M | 0.26B | 0.465 | 0.441 | 0.359 | 0.466 | P3 | 8 % |
| *V1 RemoteCLIP (Study 2)* | | *0.086* | | | | | *46 %* |
| *V2 GeoRSCLIP (Study 2)* | | *0.033* | | | | | *73 %* |

- InternVL3-1B recognises the right caption better than V1 and almost as well as V2. The
  SmolVLM2 models are far from both, and the 256M model is close to chance with P1.
- Asking one sentence at a time (P3) **hurts the strong models and helps the weak ones**
  (SmolVLM2-500M: 0.324 → 0.228). A strong model can judge a long caption at once. A weak one
  does better with short statements.
- P4 ranks like P1, because P("Yes") + P("No") ≈ 1 for these models.

## R2000 (2,000 Git-Rand tiles): values at N = 16

| Selection | CLIP ↑ | LPIPS ↓ | SSIM ↑ | FID ↓ | KID-Inception ×10³ ↓ | KID-DINOv2 ×10³ ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| N = 1: average single draw | 0.2834 | 0.3383 | 0.2603 | 39.70 | 11.84 | 1188.2 |
| V3 = InternVL3-2B, P1 | **0.2897** | **0.3367** | 0.2566 | 36.94 | 9.53 | 1024.3 |
| InternVL3-2B, P2 | 0.2892 | 0.3368 | 0.2551 | 37.15 | 9.58 | 1029.3 |
| InternVL3-2B, P3 | 0.2879 | 0.3377 | **0.2576** | 38.15 | 10.50 | 1061.4 |
| InternVL3-2B, P4 | **0.2897** | **0.3367** | 0.2565 | **36.91** | **9.52** | **1023.8** |
| InternVL3-1B, P1 | 0.2887 | 0.3401 | 0.2549 | 37.45 | 10.20 | 1040.6 |
| InternVL3-1B, P4 | 0.2888 | 0.3402 | 0.2546 | 37.23 | 10.04 | 1036.6 |
| SmolVLM2-500M, P1 | 0.2842 | 0.3395 | 0.2490 | 38.97 | 11.31 | 1177.2 |
| SmolVLM2-500M, P3 | 0.2851 | 0.3400 | 0.2497 | 38.72 | 10.98 | 1141.5 |
| SmolVLM2-256M, P1 | 0.2825 | 0.3396 | 0.2512 | 39.51 | 11.50 | 1195.6 |
| SmolVLM2-256M, P3 | 0.2835 | 0.3388 | 0.2521 | 38.90 | 11.26 | 1127.0 |

FID at every N (N = 1 is sample 0, FID 40.47; NFE per tile = 100 · N):

| Verifier | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- |
| V3 = InternVL3-2B, P1 | 38.94 | 37.87 | 37.27 | 36.94 |
| InternVL3-2B, P3 | 39.54 | 38.99 | 38.33 | 38.15 |
| InternVL3-1B, P4 | 39.01 | 37.79 | 37.37 | 37.23 |
| SmolVLM2-500M, P3 | 39.38 | 38.82 | 38.77 | 38.72 |
| SmolVLM2-256M, P1 | 39.84 | 39.69 | 39.08 | 39.51 |

Against V3 at N = 16 (R2000, paired 95 % CI; bold = the CI excludes 0):

| Verifier | Δ CLIP ×10³ | Δ FID |
| --- | --- | --- |
| InternVL3-2B, P2 | −0.5 [−1.1, +0.1] | +0.22 [−0.25, +0.79] |
| InternVL3-2B, P3 | **−1.7 [−2.5, −1.0]** | **+1.21 [+0.36, +2.01]** |
| InternVL3-2B, P4 | +0.0 [−0.1, +0.1] | −0.02 [−0.12, +0.05] |
| InternVL3-1B, P1 | **−1.0 [−1.8, −0.1]** | +0.51 [−0.41, +1.26] |
| InternVL3-1B, P4 | −0.8 [−1.7, +0.0] | +0.29 [−0.65, +1.03] |
| SmolVLM2-500M, P1 | **−5.4 [−6.5, −4.4]** | **+2.03 [+1.17, +3.04]** |
| SmolVLM2-500M, P3 | **−4.6 [−5.6, −3.6]** | **+1.79 [+0.84, +2.70]** |
| SmolVLM2-256M, P1 | **−7.1 [−8.2, −6.1]** | **+2.57 [+1.54, +3.56]** |
| SmolVLM2-256M, P3 | **−6.1 [−7.2, −5.1]** | **+1.97 [+0.97, +3.00]** |

**Protocol endpoints on R2000** (Holm within each family; the primary reading is on RFULL):

- **F1, against the average draw:** every InternVL rule (2B with P2, P3, P4; 1B with P1, P4)
  improves both CLIP and FID significantly. Of the SmolVLM2 rules only 500M with P3 improves,
  and only CLIP.
- **F2, against V3:** InternVL3-2B with P3 is significantly worse on both metrics. Every SmolVLM2
  rule is significantly worse on both. InternVL3-1B and InternVL3-2B with P2 or P4 do not
  differ significantly from V3.

## S500 (500 Git-Spatial tiles, held-out region)

Values at N = 16 (average draw: CLIP 0.2759, FID 70.96, KID-DINOv2 1312.1 ×10³):

| Verifier | CLIP | FID | KID-Inception ×10³ | KID-DINOv2 ×10³ | SSIM |
| --- | --- | --- | --- | --- | --- |
| V3 = InternVL3-2B, P1 | **0.2832** | 69.77 | 13.57 | 1212.4 | 0.3280 |
| InternVL3-2B, P2 | 0.2813 | 70.49 | 13.98 | **1162.2** | 0.3247 |
| InternVL3-2B, P3 | 0.2818 | 70.65 | 13.79 | 1189.7 | **0.3289** |
| InternVL3-2B, P4 | **0.2832** | 69.70 | 13.59 | 1208.9 | 0.3282 |
| InternVL3-1B, P1 | 0.2820 | **68.42** | 13.31 | 1202.5 | 0.3280 |
| SmolVLM2-500M, P1 | 0.2780 | 68.45 | 12.26 | 1212.4 | 0.3140 |
| SmolVLM2-500M, P3 | 0.2793 | 68.58 | 12.19 | 1177.3 | 0.3085 |
| SmolVLM2-256M, P3 | 0.2751 | 68.78 | **11.39** | 1342.2 | 0.3070 |

On 500 images the FID CIs are wide, about ±2. No FID difference against V3 is significant, and
on FID no rule is significantly better than the average draw after Holm. The CLIP findings repeat:
- every InternVL rule raises CLIP significantly;
- InternVL3-2B with P2 is significantly below V3 on CLIP (−0.0019);
- every SmolVLM2 rule is significantly below V3 on CLIP (−0.004 to −0.008).

In the held-out region SmolVLM2-500M lowers FID about as much as InternVL3-1B, and the SmolVLM2
models lower KID-Inception more than V3, but they lose more SSIM and raise CLIP little or not at all. This is noted, not concluded, until
RFULL.

## Reading (interim)

1. **The question barely matters for a good VLM; splitting the caption does.** P1, P2 and P4
   select almost the same images with InternVL3-2B. Asking one sentence at a time (P3) loses
   almost half of V3's FID gain on R2000 (−1.55 against −2.76). P1 stays the verifier.
2. **Down to about 1B, a VLM still works as a verifier.** InternVL3-1B gives 80–90 % of V3's FID
   gain on R2000 and is not significantly worse on FID, at about 80 % of the scoring time
   (0.098 vs 0.124 s per pair).
3. **Below that, it does not.** On Git-Rand, SmolVLM2-500M and -256M are close to unselected
   samples. On real tiles they are near chance. P3 helps them a little, in line with A1.
4. **A cheap test on real tiles predicts the verifier.** The A1 ranking (2B > 1B > 500M > 256M),
   which uses no generated image, is the Best-of-N ranking on R2000. A new verifier can be
   screened on real tiles before any sample is scored.

## Next

RFULL scoring and analysis (results expected around 15/12), then part B: zero-order search
against Best-of-N at equal NFE, with InternVL3-2B, P1 as the verifier in the loop.
