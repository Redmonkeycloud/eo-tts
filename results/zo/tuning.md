# Zero-order search: choice of lambda on STUNE

200 Git-Spatial tiles disjoint from S500 (protocol v3, amendment 1). Mean V3 score (InternVL3-2B, P1) of the selected sample at each budget; NFE per tile = 100 x samples.

| lambda | 4 (= Best-of-4) | 8 | 12 | 16 | pivot moved, iterations 1/2/3 | final pivot is a neighbour |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 0.9545 | 0.9712 | 0.9855 | 0.9878 | 66 % / 49 % / 42 % | 90 % |
| 0.4 | 0.9545 | 0.9835 | 0.9879 | 0.9902 | 63 % / 42 % / 34 % | 84 % |
| 0.6 | 0.9545 | 0.9751 | 0.9807 | 0.9843 | 57 % / 42 % / 34 % | 80 % |
| 0.8 | 0.9545 | 0.9768 | 0.9824 | 0.9840 | 48 % / 37 % / 28 % | 80 % |

**Chosen lambda: 0.4** (highest mean V3 score of the selected sample at budget 16 (1,600 NFE); tie -> smaller lambda).
