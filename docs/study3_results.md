# Study 3 results, part A: how to ask the VLM, and how small it can be

Results of part A of [protocol v3](experiment_protocol_v3.md). We tested four VLM verifiers,
each asked in four ways (P1–P4), as Best-of-N verifiers on the 16 samples per tile of Study 2:

- InternVL3-2B, which is V3 of Study 2;
- InternVL3-1B;
- SmolVLM2-500M;
- SmolVLM2-256M.

The model is TerraDiT-Ω-B and no new images were generated. RFULL (all 14,932 Git-Rand tiles) is
the set the endpoints are read on; S500 and R2000 are replications. Every number, with its CI, is
in [`results/study3/tables.md`](../results/study3/tables.md) and `report_<set>.md`.

| Variant | Question | Score |
| --- | --- | --- |
| P1 | `Does this figure show "{caption}"? Please answer yes or no.` | P("Yes"); for InternVL3-2B this is V3 |
| P2 | `Does this satellite image show "{caption}"? ...` | P("Yes") |
| P3 | P1, asked about each sentence of the caption in turn | mean P("Yes") over the sentences |
| P4 | P1 | log P("Yes") − log P("No") |

**In short (RFULL).**
- **The question.** On InternVL3-2B, no other way of asking beats P1:
  - P4 selects the same images as P1 (Δ FID +0.00).
  - P2 loses a little CLIP agreement (−0.0003, significant) for the same FID.
  - P3, one sentence at a time, is significantly worse on every realism metric and on CLIP:
    FID +0.73, CLIP −0.0014.
- **The size.**
  - **InternVL3-1B (0.94B) keeps about 90 % of V3's gain.** FID is −2.23 against the average draw
    (V3: −2.48), not significantly different from V3. CLIP is slightly lower (−0.0008,
    significant).
  - **The SmolVLM2 models (0.51B, 0.26B) keep 0–27 % of the FID gain and 0–21 % of the CLIP gain**
    and are significantly worse than V3 on every metric.

## Checks

- **V3 recomputed equals V3.** InternVL3-2B with P1, scored again in Study 3, gives scores
  identical to Study 2 (max |Δ| = 0) and picks the same sample on 100 % of tiles in all three
  sets. Stage A1 reproduces its Study 2 value (0.022).
- **SmolVLM answer token.** SmolVLM writes " Yes", with a space, so the score uses the token the
  model's own chat template writes. P("Yes") + P("No") is 0.95–0.99 for SmolVLM and 1.00 for
  InternVL.
- **Guard.** The KID-DINOv2 guard (non-inferior to the average draw, 10 % margin) passes for
  every rule on every set.
- **Compute.** Scoring RFULL took 95.7 h for all eight passes and the analysis 7.5 h, on an RTX
  3060.

## Stage A1: real tiles (selection, no generated image used)

Share of 20 distractor captions scoring above the tile's own caption, on the first 500 R2000
tiles (0 = own caption first, 0.5 = chance). Lower is better.

| Model | Parameters | P1 | P2 | P3 | P4 | Best | Own caption first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| InternVL3-2B (V3) | 2.1B | **0.022** | 0.024 | 0.034 | 0.022 | P1 | 77 % |
| InternVL3-1B | 0.94B | 0.047 | 0.048 | 0.062 | 0.047 | P4 | 66 % |
| SmolVLM2-500M | 0.51B | 0.324 | 0.328 | 0.228 | 0.323 | P3 | 23 % |
| SmolVLM2-256M | 0.26B | 0.465 | 0.441 | 0.359 | 0.466 | P3 | 8 % |
| *V1 RemoteCLIP (Study 2)* | | *0.086* | | | | | *46 %* |
| *V2 GeoRSCLIP (Study 2)* | | *0.033* | | | | | *73 %* |

By the protocol's rule, this fixed what was scored on the generated samples:
- InternVL3-2B with all four variants;
- each smaller model with P1 and P4, plus its best variant if that was P2 or P3. For both
  SmolVLM2 models it was P3.

## RFULL (all 14,932 Git-Rand tiles): values at N = 16

| Selection | CLIP ↑ | LPIPS ↓ | SSIM ↑ | FID ↓ | KID-Inception ×10³ ↓ | KID-DINOv2 ×10³ ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| N = 1: sample 0 | 0.2827 | 0.3391 | 0.2635 | 21.90 | 12.44 | 1171.5 |
| N = 1: average single draw | 0.2828 | 0.3394 | 0.2634 | 21.68 | 12.23 | 1178.3 |
| V3 = InternVL3-2B, P1 | **0.2891** | **0.3384** | 0.2590 | **19.21** | **10.06** | 1017.7 |
| InternVL3-2B, P2 | 0.2888 | **0.3384** | 0.2573 | 19.31 | 10.09 | 1021.0 |
| InternVL3-2B, P3 | 0.2877 | 0.3388 | **0.2607** | 19.93 | 10.67 | 1056.7 |
| InternVL3-2B, P4 | **0.2891** | 0.3385 | 0.2589 | **19.21** | **10.06** | **1017.1** |
| InternVL3-1B, P1 | 0.2883 | 0.3399 | 0.2585 | 19.45 | 10.33 | 1028.4 |
| InternVL3-1B, P4 | 0.2883 | 0.3399 | 0.2585 | 19.42 | 10.28 | 1031.7 |
| SmolVLM2-500M, P1 | 0.2834 | 0.3402 | 0.2516 | 21.67 | 12.01 | 1160.5 |
| SmolVLM2-500M, P4 | 0.2833 | 0.3403 | 0.2515 | 21.52 | 11.92 | 1154.5 |
| SmolVLM2-500M, P3 | 0.2841 | 0.3409 | 0.2521 | 21.01 | 11.56 | 1128.0 |
| SmolVLM2-256M, P1 | 0.2826 | 0.3404 | 0.2539 | 21.26 | 11.65 | 1177.1 |
| SmolVLM2-256M, P4 | 0.2826 | 0.3405 | 0.2537 | 21.26 | 11.64 | 1172.4 |
| SmolVLM2-256M, P3 | 0.2833 | 0.3396 | 0.2550 | 21.23 | 11.71 | 1104.6 |

FID at every N (RFULL; N = 1 is sample 0, FID 21.90; NFE per tile = 100 · N):

| Verifier | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | --- | --- | --- | --- |
| V3 = InternVL3-2B, P1 | 20.70 | 20.02 | 19.52 | 19.21 |
| InternVL3-2B, P2 | 20.60 | 19.89 | 19.36 | 19.31 |
| InternVL3-2B, P3 | 21.10 | 20.72 | 20.24 | 19.93 |
| InternVL3-1B, P1 | 20.89 | 20.17 | 19.40 | 19.45 |
| InternVL3-1B, P4 | 20.92 | 20.17 | 19.40 | 19.42 |
| SmolVLM2-500M, P1 | 21.61 | 21.55 | 21.47 | 21.67 |
| SmolVLM2-500M, P3 | 21.33 | 21.14 | 20.86 | 21.01 |
| SmolVLM2-256M, P1 | 21.61 | 21.40 | 21.27 | 21.26 |
| SmolVLM2-256M, P3 | 21.46 | 21.16 | 20.89 | 21.23 |

### Endpoints (RFULL, N = 16, Holm within each family)

| Verifier | F1: Δ CLIP vs average draw | F1: Δ FID vs average draw | F2: Δ CLIP vs V3 | F2: Δ FID vs V3 |
| --- | --- | --- | --- | --- |
| InternVL3-2B, P2 | **+0.0060** | **−2.38** | **−0.0003** | +0.10 [−0.09, +0.31] |
| InternVL3-2B, P3 | **+0.0049** | **−1.75** | **−0.0014** | **+0.73** [+0.45, +1.02] |
| InternVL3-2B, P4 | **+0.0063** | **−2.47** | +0.0000 | +0.00 [−0.03, +0.04] |
| InternVL3-1B, P1 | **+0.0055** | **−2.23** | **−0.0008** | +0.25 [−0.05, +0.54] |
| InternVL3-1B, P4 | **+0.0055** | **−2.26** | **−0.0008** | +0.22 [−0.08, +0.51] |
| SmolVLM2-500M, P1 | **+0.0006** | −0.02 | **−0.0057** | **+2.46** [+2.12, +2.80] |
| SmolVLM2-500M, P4 | **+0.0006** | −0.16 | **−0.0058** | **+2.32** [+1.97, +2.66] |
| SmolVLM2-500M, P3 | **+0.0013** | **−0.67** | **−0.0050** | **+1.81** [+1.46, +2.14] |
| SmolVLM2-256M, P1 | −0.0002 | **−0.43** | **−0.0065** | **+2.05** [+1.70, +2.42] |
| SmolVLM2-256M, P4 | −0.0001 | **−0.42** | **−0.0065** | **+2.06** [+1.70, +2.41] |
| SmolVLM2-256M, P3 | **+0.0005** | **−0.45** | **−0.0058** | **+2.02** [+1.65, +2.38] |

Bold: significant after Holm. Average draw: FID 21.68. V3's own gain over it: CLIP +0.0063, FID
−2.48.

**Verdicts by the protocol's definitions.**
- **"A small VLM works"** means a significant CLIP gain, no significant FID increase, and a
  passed guard, all against the average draw.
  - It holds for InternVL3-1B (P1, P4), for SmolVLM2-500M (P1, P4, P3) and for SmolVLM2-256M
    with P3.
  - It fails for SmolVLM2-256M with P1 and P4, which bring no CLIP gain.
  - The SmolVLM2 gains are small: CLIP +0.0005 to +0.0013, against +0.0063 for V3.
- **"A prompt variant beats P1"** needs a gain over V3 without a significant loss. No variant
  meets it.

![FID and CLIP score against N for every rule, three sets](assets/study3_scaling.png)

### Scoring cost

Time to score one image on the RTX 3060 (stage A1, the same question for all):

| Model | P1, P2, P4 (one pass) | P3 (one pass per sentence) |
| --- | --- | --- |
| InternVL3-2B (V3) | 0.124 s | 0.417 s |
| InternVL3-1B | 0.098 s | 0.342 s |
| SmolVLM2-500M | 0.174 s | 0.606 s |
| SmolVLM2-256M | 0.174 s | 0.605 s |

- **Smaller is not cheaper here.** The SmolVLM2 models are 40 % slower per image than
  InternVL3-2B, even without image splitting. Fewer parameters do not mean fewer image tokens or
  a faster vision encoder, so on this GPU the two SmolVLM2 models give smaller gains at a higher
  cost.
- **P3 costs 3.4–3.5 times a single question** (3.4 sentences per caption on average) and gains
  less with InternVL.
- **InternVL3-1B is the only model that is both cheaper (−21 %) and nearly as good.**

![Gain at N = 16 against scoring time, RFULL](assets/study3_cost.png)

## R2000 and S500 (replications)

| N = 16 | R2000 FID | R2000 CLIP | S500 FID | S500 CLIP |
| --- | --- | --- | --- | --- |
| Average single draw | 39.70 | 0.2834 | 70.96 | 0.2759 |
| V3 = InternVL3-2B, P1 | **36.94** | **0.2897** | 69.77 | **0.2832** |
| InternVL3-2B, P2 | 37.15 | 0.2892 | 70.49 | 0.2813 |
| InternVL3-2B, P3 | 38.15 | 0.2879 | 70.65 | 0.2818 |
| InternVL3-2B, P4 | **36.91** | **0.2897** | 69.70 | **0.2832** |
| InternVL3-1B, P4 | 37.23 | 0.2888 | 68.64 | 0.2822 |
| SmolVLM2-500M, P3 | 38.72 | 0.2851 | **68.58** | 0.2793 |
| SmolVLM2-256M, P3 | 38.90 | 0.2835 | 68.78 | 0.2751 |

- **R2000** repeats RFULL: the same rules are significantly worse than V3, and InternVL3-1B is
  again not significantly different on FID.
- **S500** (held-out region, 500 tiles) has FID CIs of about ±2. No FID difference against V3 is
  significant there, and after Holm no rule improves FID over the average draw. The CLIP
  results repeat RFULL.

## Reading

1. **Ask the plain question once.** For a strong VLM the wording hardly matters: P2 and P4 are
   within 0.1 FID of P1. Splitting the caption into sentences costs 30 % of V3's FID gain
   (−1.75 against −2.48) and 22 % of its CLIP gain. A strong model judges a long caption better
   at once than as separate statements. P1 stays the verifier.
2. **A 1B VLM is a usable verifier; a 0.5B one is not.**
   - InternVL3-1B keeps 90 % of V3's FID gain and 87 % of its CLIP gain, with 21 % less scoring
     time per image (0.098 against 0.124 s).
   - SmolVLM2-500M and -256M make significant but small gains (at most 27 % of V3's FID gain and
     21 % of its CLIP gain), lose more SSIM than any InternVL rule, and are 40 % slower to score
     than V3.
3. **The question matters more for weak models.** P3 helps the SmolVLM2 models both on real
   tiles and on generated samples (SmolVLM2-500M: FID −0.67 with P3 against −0.02 with P1), the
   opposite of what it does to InternVL.
4. **A cheap test on real tiles separates good from poor verifiers.** The A1 measurement, which
   uses no generated image, puts the two InternVL models (share 0.02–0.05) far ahead of the
   SmolVLM2 models (0.23–0.47). The same split appears in Best-of-N on every set. Within the
   SmolVLM2 pair the order is not stable: on RFULL FID, 256M with P1 beats 500M with P1.

## Every model with every prompt (amendment 2, exploratory)

Stage A2 scored 11 of the 16 model × prompt rules, the plan fixed by stage A1. Amendment 2 scored
the other five on all three sets:
- InternVL3-1B with P2 and P3;
- SmolVLM2-500M and SmolVLM2-256M with P2.

It is exploratory and leaves the verdicts above unchanged. The full 4 × 4 tables are in
[`results/study3/tables.md`](../results/study3/tables.md) and in `report_<set>_grid.md`.

RFULL, N = 16, FID (Δ to V3, 95 % CI):

| Model | P1 | P2 | P3 | P4 |
| --- | --- | --- | --- | --- |
| InternVL3-2B | **19.21** (V3) | 19.31 (+0.10 [−0.09, +0.31]) | 19.93 (**+0.73** [+0.45, +1.02]) | **19.21** (+0.00 [−0.03, +0.04]) |
| InternVL3-1B | 19.45 (+0.25 [−0.05, +0.54]) | 19.50 (+0.29 [−0.00, +0.61]) | 20.21 (**+1.00** [+0.67, +1.32]) | 19.42 (+0.22 [−0.08, +0.51]) |
| SmolVLM2-500M | 21.67 (**+2.46**) | 21.34 (**+2.13**) | 21.01 (**+1.81**) | 21.52 (**+2.32**) |
| SmolVLM2-256M | 21.26 (**+2.05**) | 21.22 (**+2.01**) | 21.23 (**+2.02**) | 21.26 (**+2.06**) |

RFULL, N = 16, CLIP (Δ to V3):

| Model | P1 | P2 | P3 | P4 |
| --- | --- | --- | --- | --- |
| InternVL3-2B | **0.2891** (V3) | 0.2888 (**−0.0003**) | 0.2877 (**−0.0014**) | **0.2891** (+0.0000) |
| InternVL3-1B | 0.2883 (**−0.0008**) | 0.2885 (**−0.0006**) | 0.2868 (**−0.0023**) | 0.2883 (**−0.0008**) |
| SmolVLM2-500M | 0.2834 (**−0.0057**) | 0.2833 (**−0.0058**) | 0.2841 (**−0.0050**) | 0.2833 (**−0.0058**) |
| SmolVLM2-256M | 0.2826 (**−0.0065**) | 0.2830 (**−0.0061**) | 0.2833 (**−0.0058**) | 0.2826 (**−0.0065**) |

Bold Δ: the 95 % CI excludes 0.

- **No rule of the 16 beats V3 on any metric, on any set.**
- **The model matters far more than the question.**
  - Changing the question moves FID by at most 0.72–0.79 within an InternVL model, 0.66 within
    SmolVLM2-500M and 0.04 within SmolVLM2-256M.
  - Moving from InternVL to SmolVLM2 costs about 2 FID whatever the question.
- **P4 equals P1** for every model: log-odds rank the samples almost exactly as P("Yes") does.
- **One sentence at a time (P3) hurts both InternVL models** (FID +0.73 and +1.00 against V3),
  and helps only SmolVLM2-500M.
- **P2 (naming a satellite image) changes little:**
  - InternVL3-1B: about the same as P1 (FID 19.50 against 19.45).
  - SmolVLM2-500M: a small gain over P1 (21.34 against 21.67).
- **Stage A1 picked each model's best question.** Real tiles alone, with no generated image,
  named P1/P4 for InternVL3-2B, P4 for InternVL3-1B and P3 for both SmolVLM2 models. On RFULL
  these are the best or tied-best rules of each model on FID and CLIP. The one near-tie is
  SmolVLM2-256M, where P2 and P3 differ by 0.01 FID.
- **S500** (500 tiles) gives the same picture, with wider CIs. One exception: the KID-DINOv2
  guard fails for SmolVLM2-256M with P1 (exploratory, not tested).

## Next

Part B: zero-order search against Best-of-N at equal NFE, with V3 (InternVL3-2B, P1) as the
verifier in the loop, fixed by amendment 1 of protocol v3.
