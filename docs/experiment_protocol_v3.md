# Experiment protocol v3 (Study 3): verifier design and search beyond Best-of-N

Fixed on 2026-12-09, before any Study 3 score or sample exists. Study 3 asks the supervisor's
three questions of 2026-11-27 about TerraDiT-Ω-B:

- **A1. How should the VLM be asked?** Does the question put to the VLM verifier change what it
  selects?
- **A2. Does a VLM below 1B parameters work?** V3 (InternVL3-2B, 2.1B) is the only verifier that
  improved realism in Study 2; do smaller VLMs do the same?
- **B. Zero-order search** (Ma et al., CVPR 2025), compared with Best-of-N at equal NFE.

Part A uses the 238,912 samples of Study 2 and generates nothing. Part B is specified in
amendment 1 below, fixed before any part B sample is generated. Everything not stated here is
as in [protocol v2](experiment_protocol_v2.md) with its amendments: model, sampler, sets,
seeds, evaluators, bootstrap.

## Part A: VLM verifiers

### Models

| Key | Model (Hugging Face, revision pinned in `eotts/scoring/vlm.py`) | Parameters |
| --- | --- | --- |
| `v3_internvl3_2b` | OpenGVLab/InternVL3-2B-hf (V3 of Study 2) | 2.09B |
| `internvl3_1b` | OpenGVLab/InternVL3-1B-hf, the same family one size down | 0.94B |
| `smolvlm2_500m` | HuggingFaceTB/SmolVLM2-500M-Video-Instruct | 0.51B |
| `smolvlm2_256m` | HuggingFaceTB/SmolVLM2-256M-Video-Instruct | 0.26B |

All run in bf16 with the language-model head in float32, as V3. SmolVLM runs without image
splitting: by default its processor upscales our 256-pixel tiles to 2,048 pixels and cuts them
into 17 crops (1,149 tokens) that add no detail; without splitting the tile is one 512-pixel
image (89 tokens), the size the vision encoder was trained on.

### Prompt variants

A *pass* runs a model over the images with one question; a *prompt variant* turns the pass
into a score. The answer token is the one the model's own chat template writes for the answer
"Yes" ("Yes" for InternVL, " Yes" for SmolVLM; the same token V3 used for InternVL3-2B).

| Variant | Pass | Question | Score |
| --- | --- | --- | --- |
| **P1** | q1 | `Does this figure show "{caption}"? Please answer yes or no.` | P("Yes"); for InternVL3-2B this is V3 |
| **P2** | q2 | `Does this satellite image show "{caption}"? Please answer yes or no.` | P("Yes") |
| **P3** | q3 | q1, asked about each sentence of the caption in turn | mean over sentences of P("Yes") |
| **P4** | q1 | as P1 | log P("Yes") − log P("No") |

P2 names the domain. P3 checks every statement of the long Git-10M captions (3–5 sentences)
separately instead of in one question. P4 uses the model's confidence in both answers. P1 and P4
come from the same pass. Sentences: split after `.` `!` `?` followed by a space and a capital,
digit or quote; a piece of fewer than 3 words is joined to the one before
(`eotts/study3/verifiers.py`, tested).

### Stage A1: real tiles only (selection)

Every model × every variant on the tiles and distractors of protocol v2, amendment 2: the first
500 R2000 tiles, each real image scored against its own caption and 20 captions of other R2000
tiles (seed 2027). Measure: the share of the 20 that score above the own caption (0 = own first,
0.5 = chance) and how often the own caption is first, with 95 % bootstrap CIs over tiles. Pairs
are scored one at a time (no padding). InternVL3-2B with P1 must reproduce its Study 2 value
(0.022).

**Rule.** A model's best variant is the one with the lowest share (ties: the lower number). No
generated sample and no evaluator is used, so the choice cannot fit the endpoints.

### Stage A2: generated samples (what is scored)

- InternVL3-2B: all four variants, so the effect of the question is measured on one model.
- Each smaller model: P1 and P4 (the question of V3, so the effect of size is measured with the
  question fixed) and, if it is P2 or P3, its best variant from A1.

Each rule selects the sample with the highest score among the first N (N = 2, 4, 8, 16), on S500
(held-out region), R2000 and RFULL (all 14,932 Git-Rand tiles). R2000 holds the same samples as
the first 2,000 RFULL tiles; it is scored separately, before RFULL, so that Git-Rand results
exist early.

**Reproducibility check (stop rule).** InternVL3-2B with P1 is V3 recomputed. It must pick the
same sample at N = 16 as the stored Study 2 V3 scores on at least 99 % of tiles. If it does not,
the analysis stops and the cause is reported before any endpoint is read.

### Metrics and references

The full suite of Study 2 for every rule and every N: CLIP score, LPIPS, SSIM, FID,
KID-Inception, KID-DINOv2. Each rule is compared with three references:

- sample 0 (the registered N = 1 reference of v2);
- the average single draw (amendment 3 of v2);
- V3 of Study 2 at the same N.

Bootstrap as in Study 2: 10,000 paired tile resamples for per-image metrics (seed 12345), and
1,000 for KID and FID (seed 54321), the same resamples for every selection. FID: values at every
N, CIs at N = 16.

### Endpoints (RFULL; S500 and R2000 are reported the same way as replications)

Two families at N = 16. Each tests every Stage A2 rule except V3 recomputed, on Δ CLIP and Δ FID,
with Holm within the family:

- **F1, does the verifier help:** against the average single draw.
- **F2, how it compares with V3:** against V3 of Study 2 at N = 16.

**Guard:** KID-DINOv2 at N = 16 is non-inferior to the average draw, with a margin of 10 % of the
average draw's KID-DINOv2.

A small VLM "works" if F1 finds a significant CLIP gain, no significant FID increase, and the
guard passes. A prompt variant "beats P1" if F2 finds a significant FID decrease without a
significant CLIP loss, or a significant CLIP gain without a significant FID increase.

### Run

```
python scripts/22_run_study3.py
```

Runs everything in order, one step at a time: A1, then scoring and analysis of S500, R2000 and
RFULL, in that order. Every step resumes where it stopped (checkpoints
every 25 tiles in A1, every 100 tiles in scoring, every 50 FID resamples in the analysis) and
skips finished work. After any interruption, run the same command again. Log:
`runs/study3/runner.log`. Results: `results/study3/` (`validity.json`, `<set>.json`,
`report_<set>.md`).

Expected time on the RTX 3060:

| Step | Time |
| --- | --- |
| A1 | about 6 h |
| RFULL scoring, InternVL3-2B (q1 and q2 about 6 h each; q3 about 6 h per sentence) | about 35 h |
| RFULL scoring, the three smaller models | about 10 h, more if A1 picks P2 or P3 for them |
| RFULL analysis | about 8 h |
| S500 and R2000, scoring and analysis | about 10 h |

About 3 to 4 days in all.

## Part B: zero-order search

To be fixed by amendment 1, before any part B sample is generated. Planned design, which is not
binding until the amendment:

- **The search (Ma et al., CVPR 2025).** Zero-order search around a pivot noise: N neighbours at
  distance λ, each denoised by the same 100-step Euler ODE sampler, scored by the verifier; the
  best becomes the new pivot.
- **Equal compute.** The comparison with Best-of-N is at equal NFE: 1,600 NFE per tile, 16
  denoised samples. Iteration 0 is Best-of-4 over Study 2 samples 0–3, so only 12 new samples per
  tile are generated. Points of comparison: 400, 800, 1,200 and 1,600 NFE.
- **λ** is tuned before the evaluation sets are touched, on tiles outside them. RFULL holds every
  Git-Rand tile, so the amendment names the tuning tiles, for example from the training split.
- **The verifier in the loop** is chosen from the part A results.
- **Sets:** S500, R2000 and RFULL, with the full metric suite.

## Amendments

None yet.

## Deviations

None yet.
