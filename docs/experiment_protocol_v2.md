# Experiment protocol, Study 2: Best-of-N for TerraDiT-Ω-B on all of Git-Rand

Version 2, written and committed on 2026-11-12, before any sample of this study was generated.
As for version 1, the git history of this file is the record of what was decided in advance.
Later changes go under [Deviations](#deviations) with date and reason.

Study 1 ([experiment_protocol.md](experiment_protocol.md), results in
[bon_results.md](bon_results.md)) ran Best-of-N with TerraDiT-Ω-XL on 2,000 Git-Rand tiles
(R2000) and 500 Git-Spatial tiles (S500). Its results stand as they are and are reported as the
**pilot study**. Study 2 is the main experiment. It changes three things, decided at the
supervision meeting of 2026-11-12:

1. **Base model:** TerraDiT-Ω-B instead of Ω-XL.
2. **Tiles:** the R2000 experiment on the **whole** Git-Rand test split (14,932 tiles), not a
   subset. Git-Spatial is not part of Study 2.
3. **FID in every experiment**, next to the other metrics, and as a primary endpoint.

Everything else is carried over from Study 1 unchanged: sampler, seeds, verifiers, evaluators,
selection rules, bootstrap, guard. Where this file says nothing, version 1 with its amendments
applies.

## Questions

**Q1. Does Best-of-N selection improve TerraDiT-Ω-B samples on Git-Rand, and how does the gain
grow with N?** N ∈ {1, 2, 4, 8, 16}, against N = 1 on the same tiles.

**Q2. Does the gain depend on the verifier and carry over to metrics the verifier never saw**,
in particular to FID, the paper's headline metric, computed exactly as in the paper on the full
split?

## Design

### Tiles

| Set | Split | Tiles | Order |
| --- | --- | --- | --- |
| RFULL | Git-Rand (test) | 14,932, all of them | `numpy.random.default_rng(0).permutation(14932)` |

The list is `configs/subsets/random_full.json`. It uses the same permutation as R2000, so its
first 2,000 tiles are exactly the R2000 tiles of Study 1, in the same order (checked when the
list was written). The order only matters for the R2000-prefix analysis below and for the
same-noise anchor; every endpoint uses all tiles. No tile is left out, so representativeness is
not a question.

### Generation

| Setting | Value |
| --- | --- |
| Model | `omega_base`: TerraDiT-Ω-B (SiT-B/2, depth 12, hidden size 768), released EMA weights, TerraDiT code at `8d90f0d` |
| Conditioning | text + geolocation + all primitives (`condition_type = omega`) |
| Sampler | upstream `euler_sampler`, 100 steps, CFG 0 |
| Samples per tile | 16, so 238,912 images |
| Precision | bf16 autocast |
| Batch size | 32 |
| Initial noise | as in Study 1: one CPU generator per sample, seeded with the first 8 bytes of `sha256("random:{hf_idx}:{k}")` |

The seeds depend only on the split, the Git-10M row and k, so the R2000 tiles get the same
initial noise in both studies. The two models still give different images.

N is not reduced and tiles are not dropped because of run time. The run is complete when all
238,912 samples exist.

### Verifiers and evaluators

Verifiers V1 (RemoteCLIP ViT-B/32), V2 (GeoRSCLIP ViT-L/14) and the V1+V2 rank average, and
evaluators E1–E5, exactly as in version 1 (models, revisions, inputs). One evaluator is added:

| Id | Metric | Kind | Relation to the verifiers |
| --- | --- | --- | --- |
| E6 | FID, Inception-v3 features (the same features as E4), on all 14,932 tiles | distribution realism | independent |

E6 uses the torchmetrics formula, covariances with the n − 1 normaliser, and the
torchmetrics Inception network that the upstream TerraDiT evaluation uses
(`eotts/stats/fid.py`). At N = 1 it is computed on one sample per tile of the full test split,
as the paper computes FID, so the N = 1 value is directly comparable with a paper-protocol
baseline. Version 1 excluded FID because it is strongly biased at 2,000 or 500 images. At
14,932 images per set, and with every comparison made at the same n on the same tiles, that
objection no longer applies.

### Endpoints

Decided now, so that no metric is singled out after the fact.

- **Primary (two metrics, three rules):** the change from N = 1 to N = 16 on RFULL of
  - E1, CLIP score (higher is better), and
  - E6, FID (lower is better),

  for V1, V2 and V1+V2. These six tests form one family, Holm-corrected.
- **Primary guard:** unchanged from version 1. E5 (KID-DINOv2) at N = 16 is non-inferior to
  N = 1: the upper bound of the 95 % CI of KID(N = 16) − KID(N = 1) is below 10 % of
  KID(N = 1), or undefined if KID(N = 1) ≤ 0 (amendment 2).
- **Reading the primary results.** For each rule we report three verdicts side by side: CLIP
  (significant gain or not), FID (significant decrease, significant increase, or no significant
  change) and the guard (pass, fail, undefined). A rule is called an **improvement** only if the
  CLIP gain is significant, FID does not increase significantly, and the guard passes. A
  significant FID increase is reported as a loss of realism, whatever CLIP does.
- **Secondary:** every evaluator (E1–E6) at every N for every rule; the scaling curves; the
  oracle for E1–E3; verifier–evaluator correlations; verifier validity on the real tiles; the
  selected-index histogram (position bias).
- **Secondary, R2000 prefix:** the same analysis restricted to the first 2,000 tiles of RFULL,
  which are the R2000 tiles of Study 1. This sets Ω-B next to the Ω-XL pilot on identical tiles
  and seeds. FID is biased at that size, so its prefix values are compared only with each other,
  never with the full-split values.

### Statistics

As version 1 (amendment 1), plus FID:

- E1–E3: mean paired difference vs N = 1, percentile bootstrap over tiles, 10,000 resamples,
  seed 12345.
- E4, E5 (KID): full-sample unbiased MMD² with the KID kernel; tile bootstrap, 1,000 resamples,
  seed 54321; within-set pairs of the same tile excluded.
- **E6 (FID):** the same 1,000 tile resamples as KID (seed 54321), so the FID and KID intervals
  are paired. For a resample with tile counts w, FID is computed from the weighted mean and the
  weighted covariance with normaliser Σw − 1. This equals FID of the resampled set with each
  tile's row repeated w times (checked in `tests/test_bon_stats.py` to 1e-9). The real-image
  statistics are resampled with the same weights. tr((S_g S_r)^½) is computed as
  Σ √eigvalsh(A S_g A) with A = S_r^½, which has the same eigenvalues as the torchmetrics form.
- p-values: 2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0)), floored at 1/B; with B = 1,000 for FID the floor is
  0.001, so the smallest Holm-adjusted FID p-value is 0.006.
- **KID computation at this size.** On 14,932 tiles the float64 CPU kernel computation is
  too slow (about 70 TFLOP per analysis). KID is computed in float32 on the GPU with TF32
  disabled and the reductions in float64 (`eotts/stats/kid.py`). The two paths agree to about
  1e-5 relative on MMD² differences (test on 3,000 × 2,048 features). As a check on real data,
  before the Study 2 analysis we re-run the Study 1 R2000 analysis with the GPU path and compare
  it with the committed `results/bon/R2000.json`. If any KID estimate or CI bound differs by more
  than 1 % of its CI width, the float64 path is used instead, however long it takes.
- All configurations are reported, including null and negative results.

### Anchors

1. **Paper-protocol baseline for Ω-B on all of Git-Rand.** `scripts/04_run_baseline.py --model
   omega_base --split random --batch-size 32`: upstream generation (fp32, upstream seed 42),
   upstream metrics (FID, sFID, CLIP, LPIPS, SSIM) and KID, like the Ω-XL baseline. The paper
   reports Ω-B only in its ablation (Table 3: FID 21.97, sFID 6.25, SSIM 0.2632, CLIP 0.2759,
   400k training steps). That table does not name the split, gives no LPIPS, and it is not
   stated whether the released `omega_base` weights are that checkpoint. We put our values next
   to these as a plausibility check, **not** as a reproduction claim.
2. **bf16 BoN-1 vs the fp32 baseline, all tiles, different noise.** E1–E3 with CIs, KID (E4,
   E5) and FID (E6) with a paired bootstrap CI.
3. **bf16 vs fp32, same noise, first 500 tiles of RFULL.** Sample 0 of these tiles is also
   generated in fp32 with the identical seed (`05_generate_bon.py --anchor-fp32 --anchor-tiles
   500`). Per-image PSNR, and E1–E4 for both.

**Stop rule** (as amendment 1.4, extended to FID): an anchor triggers it if its absolute
difference on a metric exceeds the half-width of the narrowest N = 16 vs N = 1 CI for that
metric on RFULL. This is checked for E1–E3 on anchors 2 and 3 and for FID on anchor 2. If it
triggers, we stop and report before interpreting the endpoints.

## Budget

Measured with `scripts/03_benchmark.py --model omega_base` on the RTX 3060 before this protocol
was committed: 2.34 s per image in bf16 and 3.29 s in fp32 at batch 32; fp32 vs bf16 on the
same noise, 56.2 dB mean PSNR over 8 tiles. In Study 1 the real run was 17 % slower than the
benchmark (VAE decoding, PNG writing, data loading), and the hours below include that.

| Run | Images | GPU-hours, about |
| --- | --- | --- |
| Anchor 1: paper-protocol baseline, fp32, all of Git-Rand | 14,932 | 16 |
| RFULL, 16 samples, bf16 | 238,912 | 180 |
| Anchor 3: first 500 tiles, sample 0, fp32 | 500 | 0.5 |
| Scoring (verifiers, E1–E5) | 254,344 | 12 (estimate) |
| **Total** | | **≈ 210 (about 9 days)** |

The budget does not change any decision above: N, tiles and metrics are fixed.

## Order of work

1. Anchor 1 (baseline), then the Best-of-N generation in the order of amendment 1.
2. Scoring (`06_score_bon.py`), the GPU-KID check on Study 1 R2000, the analysis
   (`10_analyze_v2.py`).

## Limitations known in advance

- One base model per study. Ω-B and Ω-XL are compared only descriptively (R2000 prefix).
- One split. Study 2 says nothing about held-out geography; the Study 1 S500 result (realism
  loss with V2, seen in DINOv2 features only) is not re-tested here.
- Two text-alignment verifiers, no structural verifier.
- No clean paper reference for Ω-B on Git-Rand (anchor 1).
- Verifier training data may overlap with Git-10M; not checked.

## Amendments

### Amendment 1 (2026-11-16): S500 and R2000 with Ω-B, run first

Written after the supervision meeting of 2026-11-16 and before any Study 2 Best-of-N sample
was generated (only anchor 1, the Ω-B baseline, had run).

1. **Sets.** Study 2 now has three sets, all with TerraDiT-Ω-B and the generation settings above:

   | Set | Tiles | Run | Role |
   | --- | --- | --- | --- |
   | S500 | the 500 Git-Spatial tiles of Study 1 | `S500_omega_base` | repeats the pilot S500 with Ω-B |
   | R2000 | the 2,000 Git-Rand tiles of Study 1 | `R2000_omega_base` | repeats the pilot R2000 with Ω-B |
   | RFULL | all 14,932 Git-Rand tiles | `RFULL_omega_base` | main set, as above |

   Order: S500, then R2000, then RFULL. The R2000 tiles are the first 2,000 tiles of RFULL and
   have the same seeds, so RFULL copies the R2000 samples instead of regenerating them
   (`05_generate_bon.py --reuse-from`; the generation code checks that model, precision, steps,
   split and batch size are the same, and records the number of copied samples).

2. **Endpoints.** The primary endpoints, the guard and the reading of the results (section
   Endpoints) apply to each set separately. Each set is its own Holm family of six tests
   (CLIP and FID × three rules). RFULL remains the main result. The R2000 tiles are part of
   RFULL, so the two are not independent; we do not combine their p-values. On S500 and R2000,
   FID is biased upward by the smaller n and is compared only within the set, never with the
   full-split baseline or the paper (as in Study 1, exploratory analysis E-1). The R2000-prefix
   analysis listed under Secondary is replaced by the R2000 set itself.

3. **Verifiers.** The supervisor's main interest is V1 (RemoteCLIP); the results report V1
   first. This changes no test: V1, V2 and V1+V2 are all scored and all in the family.

4. **Anchors per set.**

   | Anchor | S500 | R2000 | RFULL |
   | --- | --- | --- | --- |
   | 1. Paper-protocol baseline | none (no Ω-B Git-Spatial baseline) | the Git-Rand baseline (informational) | the Git-Rand baseline |
   | 2. BoN-1 bf16 vs fp32 baseline, different noise | none | baseline images of the 2,000 tiles (`R2000_omega_base_baseline_fp32`) | all tiles (`RFULL_omega_base_baseline_fp32`) |
   | 3. bf16 vs fp32, same noise | all 500 tiles (`S500_omega_base_fp32_k0`) | first 500 tiles (`R2000_omega_base_fp32_k0`) | the same 500 tiles |

   The stop rule applies per set, against that set's N = 16 CIs.

5. **A third verifier (V3), multimodal LLM.** Suggested by the supervisor: a vision-language
   model asked whether the image shows the caption, scored by the probability of "Yes"
   (VQAScore, Lin et al., ECCV 2024). Model, prompt and validity check will be fixed by a
   further amendment **before** V3 scores any Study 2 sample. V3 and any rule using it are
   secondary: they are not in the Holm family above, which stays as fixed here. V3 needs no new
   generation; it scores the same samples.

6. **Budget**, from the measured speeds (bf16 about 2.7 s per image in practice, fp32 3.8 s):

   | Run | Images | GPU-hours, about |
   | --- | --- | --- |
   | S500 + its fp32 anchor | 8,000 + 500 | 6.5 |
   | R2000 + its fp32 anchor (500 tiles) | 32,000 + 500 | 25 |
   | RFULL, the remaining 12,932 tiles | 206,912 | 156 |
   | Scoring (V1, V2, E1–E5) | about 260,000 | 10 |
   | **Total** | | **≈ 198 (about 8 days)** |

   S500 and R2000 results are available after about 1.5 days.

### Amendment 2, part A (2026-11-17): how V3 is chosen and used

Written before V3 has scored any image, real or generated. It fixes everything about V3 except
the model, and fixes how the model is chosen.

1. **Score.** The VLM sees the image and the question
   `Does this figure show "{caption}"? Please answer yes or no.`; the score is the probability
   of the token "Yes" as the first answer token, softmax over the full vocabulary (VQAScore,
   Lin et al., ECCV 2024; their default question and answer). The whole caption is used.
   Weights in bf16, the language-model head in float32 (`eotts/scoring/vlm.py`).
2. **Candidates**, all fitting the 12 GB GPU in bf16, revisions pinned in `eotts/scoring/vlm.py`:
   Qwen2.5-VL-3B-Instruct (supported by VQAScore's own package), Qwen3-VL-4B-Instruct,
   InternVL3-2B. A remote-sensing VLM (EarthDial, 4B, InternVL-based) was considered. As far
   as we found, it is distributed with the authors' own model code rather than the standard
   Hugging Face classes the three candidates load with, so it was left out to keep V3 on
   pinned, standard code.
3. **Choice, on real tiles only.** `scripts/12_vlm_validity.py`: for each of the first 500
   R2000 tiles, the real image is scored against its own caption and 20 captions of other R2000
   tiles (drawn once, seed 2027), one pair at a time. Measure: the share of the 20 that score
   above the own caption. **V3 is the candidate with the lowest mean share.** V1 and V2 are
   measured on the same sets for comparison. No generated sample and no evaluator is used, so
   the choice cannot be fitted to the endpoints. Part B of this amendment records the result
   and the chosen model before V3 scores any generated sample.
4. **Use.** V3 scores all 16 samples of every tile of S500, R2000 and RFULL (one tile per batch,
   so no prompt padding). Two rules are added: `v3` (best of N by V3) and `v1+v3` (rank average
   of V1 and V3, ties broken by V3; V1 because it is the supervisor's main interest). Both are
   **secondary**: reported with all metrics and CIs at every N, but not in the primary Holm
   family, which stays CLIP and FID × {V1, V2, V1+V2} per set (amendment 1).

### Amendment 2, part B (2026-11-18): result of the choice, V3 = InternVL3-2B

Recorded before V3 scored any generated sample. Output: `results/bon_v2/vlm_validity.md`.

| Verifier | Share of distractors above own caption [95 % CI] | Own caption first [95 % CI] | P(yes)+P(no) | s/pair |
| --- | --- | --- | --- | --- |
| V1 RemoteCLIP-B/32 | 0.086 [0.074, 0.097] | 0.456 [0.412, 0.502] | – | – |
| V2 GeoRSCLIP-L/14 | 0.033 [0.026, 0.041] | 0.730 [0.692, 0.766] | – | – |
| Qwen2.5-VL-3B | 0.042 [0.035, 0.051] | 0.622 [0.578, 0.666] | 0.995 | 0.194 |
| **InternVL3-2B** | **0.022 [0.017, 0.028]** | **0.768 [0.732, 0.804]** | 1.000 | 0.135 |

**V3 = InternVL3-2B** (`v3_internvl3_2b`), the lowest share, by the rule of part A. It is also
the best of all verifiers on this check, CLIP-based ones included. P(yes)+P(no) ≈ 1 confirms
that both models answer in the expected yes/no format.

**Deviation: Qwen3-VL-4B was not measured.** It ran at about 94 s per tile (4.5 s per pair),
30 times slower than the other two, also with nothing else on the GPU; its 8.9 GB of bf16
weights leave too little room on the 12 GB card, which then spills into system memory. Scoring
the Study 2 samples with it would take about 300 h for RFULL alone. It was stopped after 50
tiles, before any result of it was computed or seen, and is excluded as infeasible on this
hardware. The choice is therefore between the two candidates that ran.

### Amendment 3 (2026-11-18): a second N = 1 reference, the average single draw

Written after report 1 below, before any RFULL sample beyond the R2000 tiles exists.

1. **Why.** The registered N = 1 reference is sample 0, one draw. Report 1 found that with Ω-B,
   sample 0 has the worst FID of the 16 draws on R2000 and S500 (about 3 SD above samples
   1–15), while it is ordinary on every per-image metric, every verifier score and every simple
   image statistic (`results/bon_v2/sample0_check.md`), and ordinary with Ω-XL on the same
   seeds. No defect in generation or scoring was found: sample 0 reproduces under a different
   batch layout and in fp32 (anchor 3), and its scores are in line with the other 15. A single
   draw is a noisy reference for set-level metrics; the average over the 16 draws estimates the
   same quantity, "N = 1", with far less noise.
2. **What changes.** Nothing in the registered analysis: primary endpoints, guard, Holm family
   and the reading of results keep sample 0 as the reference. **Added, for every set and every
   cell:** the same differences against the average single draw — per-image metrics against
   each tile's mean over its 16 samples, KID and FID against the mean of KID and FID over the
   16 draws "sample k of every tile", on the same bootstrap resamples. These are secondary and
   are reported next to the registered ones, never instead of them.
3. **For S500 and R2000** this reference is applied after their results were seen, and is
   labelled post-hoc there. For RFULL it is fixed now.

## Reports

### Report 1 (2026-11-18): the stop rule triggered on R2000

Recorded as the stop rule requires, before the R2000 endpoints are interpreted.

- **What triggered.** Anchor 2 on R2000: FID of BoN sample 0 (bf16, per-sample seeds) is
  40.47, FID of the fp32 paper-protocol baseline images of the same 2,000 tiles is 39.35;
  Δ = +1.13 [+0.01, +1.99] (p = 0.048). The half-width of the narrowest N = 16 FID CI on R2000
  is 1.06 (V2). 1.13 > 1.06.
- **What did not trigger.** E1–E3 on anchors 2 and 3 of R2000, and every check on S500.
  Anchor 3 (same noise, bf16 vs fp32) shows no precision effect: PSNR 47.1 dB on R2000 and
  51.0 dB on S500, E1–E3 differences ≤ 0.0004. The GPU KID path matched the float64 pilot
  results (worst deviation 2.5 × 10⁻⁴ of a CI width; threshold 10⁻²).
- **What the two images of anchor 2 differ in.** Not precision (anchor 3), but the noise draw:
  the baseline uses the upstream seed and batch order, BoN sample 0 our per-sample seeds. So
  the 1.13 is a difference between two random draws of the same model at n = 2,000.
- **Decision.** The R2000 FID endpoints are reported but not interpreted until a diagnostic
  has measured how far FID moves between independent draws at this n. That diagnostic
  (`scripts/13_null_draws.py`: FID and KID of sample k of every tile, k = 0 … 15, i.e. 16
  independent draws without selection) was written after the trigger and is **post-hoc**; it is
  labelled so wherever it is used. CLIP and the KID-DINOv2 guard on R2000, all S500 results, and
  the RFULL generation are not affected by the trigger. The stop rule is applied to RFULL
  separately, as fixed.
- **Post-hoc result (2026-11-18, `results/bon_v2/null_draws.md`).** Across the 16 draws, FID
  on R2000 is 39.70 ± 0.34 (range 39.17–40.47) and two draws differ by 0.32 at the median and
  0.92 at the 95th percentile. The fp32 baseline (39.35) is an ordinary draw. **Sample 0 is
  not**: it has the highest FID of the 16 draws on R2000 (40.47) and on S500 (73.17; others
  69.75–72.74), and the highest KID-Inception on both, about 3 SD above the mean of samples
  1–15. With Ω-XL and the same seeds, sample 0 is ordinary (R2000 29.38, draws 29.32 ± 0.28).
  Sample 0 is the N = 1 reference of every comparison, so every distribution-metric difference
  vs N = 1 on S500 and R2000 is measured against an unusually poor reference. The cause is not
  yet known; `scripts/14_sample0_check.py` (post-hoc) compares sample 0 with samples 1–15 on
  every score and on simple image statistics. No result of S500 or R2000 on FID, KID-Inception
  or KID-DINOv2 is interpreted until the cause is found.

### Report 2 (2026-11-27): the stop rule triggered on RFULL, narrowly

Recorded as the stop rule requires, before the RFULL endpoints are interpreted
(`results/bon_v2/anchors_RFULL.json`).

- **What triggered.** Anchor 2 on RFULL: FID of BoN sample 0 (bf16, per-sample seeds) is
  21.90, FID of the fp32 paper-protocol baseline is 21.51; Δ = +0.390 [−0.021, +0.773]
  (p = 0.064). The half-width of the narrowest N = 16 FID CI on RFULL is 0.383 (V1+V2).
  0.390 > 0.383, by 0.007. The CI of the anchor difference itself includes 0.
- **What did not trigger.** E1–E3 on anchors 2 and 3: every difference ≤ 0.0002 (anchor 2,
  all CIs include 0) and ≤ 0.0001 (anchor 3, same noise, 500 tiles, PSNR 47.1 dB). Anchor 1:
  our Ω-B baseline FID 21.51 vs 21.97 in the paper's ablation, SSIM 0.2636 vs 0.2632.
- **The same cause as report 1, now with the reference fixed in advance.** The 16 single draws
  (sample k of every tile) have FID 21.68 ± 0.12 (range 21.46–21.90); two draws differ by
  0.12 at the median and 0.33 at the 95th percentile. Sample 0 is again the highest of the 16
  (21.90, z = +2.0 against samples 1–15); the fp32 baseline (21.51) is an ordinary draw
  (z = −1.4). Sample 0 against the average single draw: Δ FID +0.215 [−0.052, +0.492]. So
  the anchor difference is the noise draw of sample 0, not precision (anchor 3) and not the
  pipeline: the baseline images and sample 0 were scored by the same code.
- **Decision.** As fixed by amendment 3 before any RFULL sample beyond R2000 existed, the
  RFULL distribution metrics are read against both references: the registered sample 0
  (primary endpoints, unchanged) and the average single draw (secondary, not post-hoc on
  RFULL). Where the two disagree on FID, the text says so. CLIP, LPIPS, SSIM and the
  KID-DINOv2 guard are not affected by the trigger.

## Deviations

None yet.
