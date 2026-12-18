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

Fixed by [amendment 1](#amendment-1-2026-12-15-part-b-zero-order-search), on 2026-12-15, after
the part A results and before any part B sample was generated.

## Amendments

### Amendment 1 (2026-12-15): part B, zero-order search

Fixed after part A was complete on all three sets, before any part B sample was generated. It
replaces the planned design that stood in this protocol until now.

**Question.** At equal compute, does a zero-order search over the initial noise (Ma et al., CVPR
2025) select better samples than Best-of-N with the same verifier?

**Verifier in the loop: V3** (InternVL3-2B, P1: P("Yes") to `Does this figure show "{caption}"?
Please answer yes or no.`). Part A found no prompt that beats P1 and no smaller VLM that matches
it. With V3, Best-of-N is the Study 2 selection itself, so the comparison changes only the search.

**The search,** per tile. It uses the 100-step Euler ODE sampler of Study 2, bf16, CFG 0, which
is deterministic given the noise.

- **Iteration 0:** the Study 2 samples 0–3 and their stored V3 scores (Best-of-4). Their best is
  the pivot.
- **Iterations 1–3:** 4 neighbours of the pivot,
  x = sqrt(1 − λ²) · pivot + λ · ε, with ε ~ N(0, I) seeded by
  sha256("zo:{split}:{hf_idx}:{i}:{j}") (first 8 bytes, CPU generator, as in Study 2).
  - Each neighbour is denoised and scored with V3.
  - The best of {pivot, the 4 neighbours} becomes the new pivot. A tie keeps the pivot.
- **Sample indices:** neighbour j of iteration i is sample k = 16 + 4(i − 1) + j (16..27). The
  noise of any sample is rebuilt from the seeds and the pivot history.
- **Budgets:** after iteration i the search has denoised 4(i + 1) samples: 400, 800, 1,200 and
  1,600 NFE per tile. The selection at each budget is the pivot.
- **Equal compute:** Best-of-N at the same budget denoises and scores the same number of samples,
  so NFE and verifier calls are equal. The search runs in four sequential rounds, Best-of-N in
  one; wall-clock time is not compared.
- **Two departures from Ma et al.:**
  - Neighbours are drawn by the variance-preserving mix above, not uniformly from a ball of
    radius λ. Every neighbour then has the N(0, I) marginal the sampler was trained on.
    λ = 1 would be an independent draw (random search); λ → 0 stays at the pivot.
  - The search starts from the best of 4 independent draws, not from one draw. Its first
    budget therefore equals Best-of-4 exactly, and the two methods differ only in how they
    spend the remaining 12 samples.

**λ, tuned on STUNE before any evaluation set is searched.**

- **Grid:** λ ∈ {0.2, 0.4, 0.6, 0.8}.
- **STUNE:** 200 Git-Spatial tiles, positions 500–699 of the seed-0 permutation whose positions
  0–499 are S500 (checked when the list is written). No tile is in S500, R2000 or RFULL.
- **STUNE base samples:** samples 0–3 are generated with the Study 2 seeds and settings and scored
  with V3.
- **Criterion:** the highest mean V3 score of the selected sample at 1,600 NFE. A tie goes to the
  smaller λ.
- **Only V3 is computed on STUNE.** No evaluator and no FID, so the tuning sees nothing that is
  later tested.
- **Output:** results/zo/tuning.json. The evaluation sets use that λ and nothing else.

**Sets, in this order:** S500, R2000, RFULL. RFULL is primary; S500 and R2000 are replications,
as in part A.

- **Reuse of R2000 in RFULL.** The R2000 tiles are the first 2,000 RFULL tiles, with the same seeds.
  A tile whose four base V3 scores are identical in both runs has the same search in both, so its
  R2000 trajectory (images, scores, pivots) is copied into RFULL.
- A tile whose base scores differ is searched anew. The count of each kind is recorded.

**Evaluation.**

- **Metrics and statistics:** the full part A suite and bootstrap.
  - Per-image: CLIP, LPIPS, SSIM, with 10,000 paired tile resamples (seed 12345).
  - Set-level: FID, KID-Inception, KID-DINOv2, with 1,000 resamples (seed 54321), on the same
    resamples for every selection.
- **What is evaluated:** samples 16–27 are scored with the Study 2 evaluators and features.
- **Selections, all with V3:**
  - **BoN-n:** the best of samples 0..n − 1, for n = 2, 4, 8, 12, 16.
  - **ZO-n:** the pivot at budget n, for n = 4, 8, 12, 16.
- **References:** sample 0 and the average single draw, as in part A.
- **FID CIs** at n = 16 only; FID values at every n.

**Endpoints,** per set; the verdict is read on RFULL.

- **Family:** ZO-16 − BoN-16 on CLIP and on FID, with Holm over the two. Tests are two-sided.
- **Guard:** KID-DINOv2 of ZO-16 must be non-inferior to BoN-16, with a margin of 10 % of
  BoN-16's value.
- **Verdict:**
  - **"Zero-order is better at equal NFE":** at least one of the two metrics is significantly
    better, neither is significantly worse, and the guard passes.
  - **"Zero-order is worse":** at least one metric is significantly worse and neither is
    significantly better.
  - **Otherwise:** "no difference detected", or "mixed".
- **Descriptive, not tested:**
  - ZO-n − BoN-n at n = 8 and 12, on every metric and on the V3 score;
  - ZO-16 and BoN-16 against the average single draw;
  - how often the pivot moves in each iteration, and how often the final pivot is a neighbour.

**Checks.** If either check fails, stop and report.

- **ZO-4 = BoN-4** on every tile, by construction.
- **Batch size:** Study 2 scored the 16 samples of a tile in one batch; the loop scores 4. Samples
  0–3 of the first 100 tiles of each evaluation set are scored again in batches of 4, and must give
  the same best of 4 on ≥ 99 % of tiles.

**Compute.**

| Work | Images |
| --- | --- |
| Generate and score with V3 | 195,584 |
| — STUNE | 800 base + 4 λ × 2,400 neighbours |
| — S500 | 6,000 |
| — R2000 | 24,000 |
| — RFULL | 155,184 (14,932 tiles × 12, less the 24,000 from R2000) |
| Score with the evaluators | 209,184 |

`scripts/26_run_zo.py --dry-run` gives a time estimate from the Study 2 generation rate.

**Implementation.**

- Code: `eotts/zo/` (search, GPU renderer and in-loop scorer, tuning, analysis).
- Scripts:
  - `scripts/24_zo.py`: the GPU steps;
  - `scripts/25_analyze_zo.py`: the analysis;
  - `scripts/26_run_zo.py`: everything in order, resumable after any interruption.
- Tests: `tests/test_zo.py`.
- Results: `results/zo/`.

### Amendment 2 (2026-12-15): every VLM with every prompt variant (exploratory)

Added after part A was complete on all three sets, before part B starts. Stage A2 scored the plan
fixed by stage A1, which covers 11 of the 16 model × prompt rules. The other five are now scored
too, so that the prompt question is answered for every model and not only for InternVL3-2B:

- InternVL3-1B with P2 and P3 (passes q2, q3);
- SmolVLM2-500M and SmolVLM2-256M with P2 (pass q2).

**Status: exploratory.**
- It does not change the endpoints, families or verdicts of part A, which were fixed before
  these results existed.
- Each set is analysed with all 16 rules, exactly as in stage A2: same metrics, same bootstrap,
  and differences to the average draw and to V3. Results go to `results/study3/<set>_grid.json`
  and `report_<set>_grid.md`.
- The Holm families in those files cover 15 rules and are reported for completeness only.

**Sets:** S500 and R2000, and RFULL if it could be afforded. RFULL was added on 2026-12-15,
when the run started and before any result of this amendment existed. All three sets were scored
(completed 2026-12-17).

**Cost:** 0.79 s per image for the four passes together (stage A1 times). Measured scoring
time was 1.0 h on S500, 4.1 h on R2000 and 30.7 h on RFULL. The analysis took 0.2, 2.3 and 9.3 h.

**Implementation:** `scripts/27_run_grid.py`, which is resumable and skips passes already scored,
and `scripts/21_analyze_v3.py --grid`.

### Amendment 3 (2026-12-18): V3 in the loop scores in batches of 16

Fixed after the λ tuning on STUNE and before any sample of an evaluation set was generated.

**What happened.** The batch check of amendment 1 failed on S500. Samples 0–3 of 100 tiles,
scored by V3 in one batch of 4, gave:
- the same best of 4 as the stored Study 2 scores on only 96 % of tiles (criterion ≥ 99 %);
- a maximum |Δ score| of 0.056.

As amendment 1 requires, the run stopped.

**Cause.** The only difference from Study 2 is the batch size: Study 2 scored the 16 samples of a
tile in one batch. In bf16 the GPU chooses its kernels by batch shape, so the same image gets a
slightly different score in a batch of 4.

**Change.** V3 in the loop scores the 4 neighbours of an iteration in a batch of 16, the 4 images
repeated four times, and keeps the first 4 scores. Each image is scored independently of the
others in its batch, so this reproduces Study 2's batch shape and changes nothing else.
- The batch check is repeated with this scoring, with the same criterion (≥ 99 %). Both checks
  are kept in `zo_meta.json` (`batch_check_history`, `batch_check`).
- If it fails again, the run stops and the choice is reported here.

**STUNE is unchanged.** Its base samples and neighbours were all scored in batches of 4. The
tuning compared λ values under one consistent scoring, so the chosen λ = 0.4 stands.

## Deviations

- **2026-12-18, part B, implementation only.** During the λ tuning on STUNE, the second
  iteration of every λ rendered at 23–28 s per image instead of 2.9. It was always the second
  TerraDiT renderer loaded in the same process, after the first renderer and the V3 scorer had been
  released. The likely cause is GPU memory not returned, which spills into shared memory on Windows.
  - **Fix:** each search iteration now runs in a fresh process (`--max-iters 1`, called by
    `scripts/26_run_zo.py`), and the render log reports GPU memory.
  - **Effect on results:** none. The images depend only on the seeds and the pivot history, the
    images already written were kept, and the search resumes where it stopped.
