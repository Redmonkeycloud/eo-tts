# Study 3, stage A1: VLM verifiers on real tiles (R2000, first 500 tiles, 20 distractor captions)

Share of distractor captions scoring above the tile's own caption (0 = own caption first, 0.5 = chance) and how often the own caption is first; 95 % bootstrap CIs over tiles. Lower share is better.

| Model | Prompt | Share above own [95 % CI] | Own caption first [95 % CI] |
| --- | --- | --- | --- |
| InternVL3-2B | P1: P(yes), VQAScore question **(best)** | 0.022 [0.017, 0.028] | 0.768 [0.732, 0.804] |
| InternVL3-2B | P2: P(yes), satellite-image question | 0.024 [0.018, 0.031] | 0.758 [0.722, 0.794] |
| InternVL3-2B | P3: mean P(yes) over the caption's sentences | 0.034 [0.028, 0.041] | 0.678 [0.636, 0.720] |
| InternVL3-2B | P4: log P(yes) − log P(no) | 0.022 [0.017, 0.029] | 0.768 [0.732, 0.804] |
| InternVL3-1B | P1: P(yes), VQAScore question | 0.047 [0.038, 0.058] | 0.654 [0.614, 0.696] |
| InternVL3-1B | P2: P(yes), satellite-image question | 0.048 [0.039, 0.058] | 0.634 [0.592, 0.676] |
| InternVL3-1B | P3: mean P(yes) over the caption's sentences | 0.062 [0.053, 0.073] | 0.530 [0.486, 0.572] |
| InternVL3-1B | P4: log P(yes) − log P(no) **(best)** | 0.047 [0.038, 0.057] | 0.662 [0.622, 0.704] |
| SmolVLM2-500M | P1: P(yes), VQAScore question | 0.324 [0.300, 0.347] | 0.116 [0.090, 0.146] |
| SmolVLM2-500M | P2: P(yes), satellite-image question | 0.328 [0.306, 0.351] | 0.090 [0.066, 0.116] |
| SmolVLM2-500M | P3: mean P(yes) over the caption's sentences **(best)** | 0.228 [0.207, 0.250] | 0.226 [0.190, 0.264] |
| SmolVLM2-500M | P4: log P(yes) − log P(no) | 0.323 [0.299, 0.346] | 0.114 [0.088, 0.142] |
| SmolVLM2-256M | P1: P(yes), VQAScore question | 0.465 [0.440, 0.488] | 0.048 [0.030, 0.066] |
| SmolVLM2-256M | P2: P(yes), satellite-image question | 0.441 [0.416, 0.465] | 0.050 [0.032, 0.070] |
| SmolVLM2-256M | P3: mean P(yes) over the caption's sentences **(best)** | 0.359 [0.335, 0.382] | 0.078 [0.056, 0.102] |
| SmolVLM2-256M | P4: log P(yes) − log P(no) | 0.466 [0.440, 0.489] | 0.048 [0.030, 0.068] |

Study 2 on the same tiles: v1_remoteclip_b32 share 0.086, own first 0.456, v2_georsclip_l14 share 0.033, own first 0.730, v3_internvl3_2b share 0.022, own first 0.768. InternVL3-2B P1 here must reproduce the Study 2 V3 value.

| Model | Pass | s/pair | P(yes)+P(no) | sentences per caption |
| --- | --- | --- | --- | --- |
| InternVL3-2B | q1 | 0.124 | 1.000 | nan |
| InternVL3-2B | q2 | 0.124 | 1.000 | nan |
| InternVL3-2B | q3 | 0.417 | nan | 3.44 |
| InternVL3-1B | q1 | 0.098 | 0.998 | nan |
| InternVL3-1B | q2 | 0.097 | 0.997 | nan |
| InternVL3-1B | q3 | 0.342 | nan | 3.44 |
| SmolVLM2-500M | q1 | 0.174 | 0.949 | nan |
| SmolVLM2-500M | q2 | 0.174 | 0.938 | nan |
| SmolVLM2-500M | q3 | 0.606 | nan | 3.44 |
| SmolVLM2-256M | q1 | 0.174 | 0.989 | nan |
| SmolVLM2-256M | q2 | 0.174 | 0.986 | nan |
| SmolVLM2-256M | q3 | 0.605 | nan | 3.44 |

Scored on the generated samples (stage A2): v3_internvl3_2b:P1, v3_internvl3_2b:P2, v3_internvl3_2b:P3, v3_internvl3_2b:P4, internvl3_1b:P1, internvl3_1b:P4, smolvlm2_500m:P1, smolvlm2_500m:P4, smolvlm2_500m:P3, smolvlm2_256m:P1, smolvlm2_256m:P4, smolvlm2_256m:P3.
