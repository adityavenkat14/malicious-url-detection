# Model comparison (auto-generated from reports/runs/*/metrics.json)

All numbers are on the INTERNAL test split of each split type; thresholds were selected on the validation split.
Values are mean ± std over seeds (n_seeds column). Nothing in this file is hand-edited.

## Split: domain

| Model | seeds | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR @ val-FPR 1% | Precision @ val-FPR 1% | F1 @ 0.5 | FPR @ 0.5 |
|---|---|---|---|---|---|---|---|---|
| C: Random Forest (lexical features) | 3 | 0.9715 ± 0.0077 | 0.9102 ± 0.0240 | 0.6507 ± 0.1036 | 0.01000 ± 0.00341 | 0.9342 ± 0.0138 | 0.8289 ± 0.0323 | 0.02414 ± 0.00205 |
| A: URLNet (original, re-implemented) | 3 | 0.9824 ± 0.0039 | 0.9271 ± 0.0095 | 0.6819 ± 0.0477 | 0.00739 ± 0.00145 | 0.9520 ± 0.0058 | 0.8360 ± 0.0340 | 0.06350 ± 0.01725 |
| B: URLNet + per-word char-CNN (proposed) | 3 | 0.9851 ± 0.0034 | 0.9283 ± 0.0086 | 0.7384 ± 0.0852 | 0.00849 ± 0.00094 | 0.9486 ± 0.0066 | 0.8510 ± 0.0484 | 0.05595 ± 0.02887 |

FPR = 0.1% operating point (reliable):

| Model | TPR @ val-FPR 0.1% | test FPR @ val-FPR 0.1% |
|---|---|---|
| C: Random Forest (lexical features) | 0.3815 ± 0.1583 | 0.00189 ± 0.00138 |
| A: URLNet (original, re-implemented) | 0.2328 ± 0.1203 | 0.00120 ± 0.00105 |
| B: URLNet + per-word char-CNN (proposed) | 0.3199 ± 0.2768 | 0.00194 ± 0.00169 |

## Split: random

| Model | seeds | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR @ val-FPR 1% | Precision @ val-FPR 1% | F1 @ 0.5 | FPR @ 0.5 |
|---|---|---|---|---|---|---|---|---|
| C: Random Forest (lexical features) | 3 | 0.9868 ± 0.0003 | 0.9582 ± 0.0028 | 0.8168 ± 0.0181 | 0.01054 ± 0.00239 | 0.9445 ± 0.0117 | 0.8866 ± 0.0035 | 0.01425 ± 0.00512 |
| A: URLNet (original, re-implemented) | 3 | 0.9936 ± 0.0017 | 0.9750 ± 0.0090 | 0.8785 ± 0.0252 | 0.01001 ± 0.00092 | 0.9506 ± 0.0054 | 0.9139 ± 0.0190 | 0.02198 ± 0.00982 |
| B: URLNet + per-word char-CNN (proposed) | 3 | 0.9953 ± 0.0016 | 0.9818 ± 0.0070 | 0.9036 ± 0.0431 | 0.01001 ± 0.00148 | 0.9521 ± 0.0049 | 0.9255 ± 0.0152 | 0.01812 ± 0.00257 |

FPR = 0.1% operating point (reliable):

| Model | TPR @ val-FPR 0.1% | test FPR @ val-FPR 0.1% |
|---|---|---|
| C: Random Forest (lexical features) | 0.5933 ± 0.0222 | 0.00095 ± 0.00036 |
| A: URLNet (original, re-implemented) | 0.7067 ± 0.0509 | 0.00182 ± 0.00058 |
| B: URLNet + per-word char-CNN (proposed) | 0.7261 ± 0.1005 | 0.00113 ± 0.00085 |

## Split: temporal

| Model | seeds | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR @ val-FPR 1% | Precision @ val-FPR 1% | F1 @ 0.5 | FPR @ 0.5 |
|---|---|---|---|---|---|---|---|---|
| C: Random Forest (lexical features) | 3 | 0.9641 ± 0.0009 | 0.8658 ± 0.0016 | 0.5534 ± 0.0037 | 0.00786 ± 0.00004 | 0.9313 ± 0.0005 | 0.7132 ± 0.0015 | 0.01401 ± 0.00179 |
| A: URLNet (original, re-implemented) | 3 | 0.9666 ± 0.0011 | 0.8570 ± 0.0062 | 0.5540 ± 0.0324 | 0.01439 ± 0.00159 | 0.8813 ± 0.0060 | 0.7777 ± 0.0126 | 0.05480 ± 0.01007 |
| B: URLNet + per-word char-CNN (proposed) | 3 | 0.9624 ± 0.0139 | 0.8421 ± 0.0483 | 0.5453 ± 0.1030 | 0.01679 ± 0.00068 | 0.8591 ± 0.0279 | 0.7798 ± 0.0462 | 0.06026 ± 0.00725 |

FPR = 0.1% operating point (reliable):

| Model | TPR @ val-FPR 0.1% | test FPR @ val-FPR 0.1% |
|---|---|---|
| C: Random Forest (lexical features) | 0.2587 ± 0.0125 | 0.00075 ± 0.00015 |
| A: URLNet (original, re-implemented) | 0.2175 ± 0.0530 | 0.00123 ± 0.00053 |
| B: URLNet + per-word char-CNN (proposed) | 0.2094 ± 0.0320 | 0.00180 ± 0.00053 |

## Cost

| Model | parameters (trees: nodes) | checkpoint MB | batch ms/URL (CPU) | single-URL ms (CPU) | train s |
|---|---|---|---|---|---|
| C: Random Forest (lexical features) | 1,333,784 | 30.55 | 0.328 | 33.98 | 87 |
| A: URLNet (original, re-implemented) | 2,754,839 | 10.98 | 2.601 | 9.26 | 1347 |
| B: URLNet + per-word char-CNN (proposed) | 2,779,639 | 11.07 | 2.642 | 15.03 | 1737 |

## Paired bootstrap tests on identical test sets (B − A etc.; 95% percentile CI)

| A | B | split | seed | ΔROC-AUC [CI] | ΔPR-AUC [CI] | ΔTPR@val-FPR1% [CI] | ΔFPR@val-FPR1% [CI] |
|---|---|---|---|---|---|---|---|
| urlnet_baseline | urlnet_pwcnn | domain | 13 | -0.0003 [-0.0016, +0.0009] | -0.0012 [-0.0064, +0.0042] | +0.0168 [+0.0004, +0.0328] | +0.00276 [+0.00130, +0.00419] |
| urlnet_baseline | urlnet_pwcnn | domain | 42 | +0.0020 [+0.0007, +0.0032] | +0.0018 [-0.0031, +0.0071] | +0.0933 [+0.0774, +0.1078] | +0.00069 [-0.00092, +0.00217] |
| urlnet_baseline | urlnet_pwcnn | domain | 2024 | +0.0064 [+0.0049, +0.0080] | +0.0027 [-0.0044, +0.0100] | +0.0594 [+0.0461, +0.0731] | -0.00015 [-0.00168, +0.00123] |
| urlnet_baseline | urlnet_pwcnn | random | 13 | +0.0009 [+0.0004, +0.0015] | +0.0021 [+0.0003, +0.0039] | +0.0291 [+0.0203, +0.0378] | +0.00223 [+0.00046, +0.00384] |
| urlnet_baseline | urlnet_pwcnn | random | 42 | +0.0028 [+0.0021, +0.0035] | +0.0104 [+0.0082, +0.0126] | +0.0501 [+0.0405, +0.0598] | +0.00015 [-0.00146, +0.00176] |
| urlnet_baseline | urlnet_pwcnn | random | 2024 | +0.0013 [+0.0005, +0.0022] | +0.0078 [+0.0044, +0.0116] | -0.0039 [-0.0143, +0.0068] | -0.00238 [-0.00392, -0.00091] |
| urlnet_baseline | urlnet_pwcnn | temporal | 13 | +0.0040 [+0.0020, +0.0061] | +0.0236 [+0.0148, +0.0327] | +0.0991 [+0.0809, +0.1171] | +0.00143 [-0.00075, +0.00360] |
| urlnet_baseline | urlnet_pwcnn | temporal | 42 | -0.0191 [-0.0221, -0.0164] | -0.0627 [-0.0719, -0.0532] | -0.0812 [-0.0996, -0.0615] | +0.00473 [+0.00276, +0.00672] |
| urlnet_baseline | urlnet_pwcnn | temporal | 2024 | +0.0028 [+0.0003, +0.0051] | -0.0058 [-0.0150, +0.0025] | -0.0441 [-0.0611, -0.0270] | +0.00105 [-0.00127, +0.00314] |
| random_forest | urlnet_baseline | domain | 13 | +0.0131 [+0.0103, +0.0161] | +0.0258 [+0.0173, +0.0341] | +0.0875 [+0.0626, +0.1118] | -0.00031 [-0.00198, +0.00145] |
| random_forest | urlnet_baseline | domain | 42 | +0.0063 [+0.0040, +0.0087] | -0.0021 [-0.0106, +0.0066] | -0.0256 [-0.0446, -0.0065] | -0.00392 [-0.00605, -0.00207] |
| random_forest | urlnet_baseline | domain | 2024 | +0.0131 [+0.0105, +0.0160] | +0.0271 [+0.0190, +0.0353] | +0.0315 [+0.0137, +0.0494] | -0.00360 [-0.00533, -0.00184] |
| random_forest | urlnet_baseline | random | 13 | +0.0085 [+0.0069, +0.0101] | +0.0243 [+0.0201, +0.0286] | +0.0714 [+0.0585, +0.0846] | -0.00299 [-0.00504, -0.00084] |
| random_forest | urlnet_baseline | random | 42 | +0.0064 [+0.0047, +0.0081] | +0.0153 [+0.0115, +0.0193] | +0.0546 [+0.0400, +0.0679] | +0.00177 [-0.00008, +0.00353] |
| random_forest | urlnet_baseline | random | 2024 | +0.0056 [+0.0040, +0.0071] | +0.0108 [+0.0053, +0.0163] | +0.0592 [+0.0447, +0.0735] | -0.00038 [-0.00239, +0.00162] |
| random_forest | urlnet_baseline | temporal | 13 | +0.0029 [-0.0007, +0.0061] | -0.0102 [-0.0222, +0.0016] | -0.0023 [-0.0224, +0.0170] | +0.00683 [+0.00467, +0.00906] |
| random_forest | urlnet_baseline | temporal | 42 | +0.0014 [-0.0019, +0.0047] | -0.0146 [-0.0269, -0.0035] | -0.0265 [-0.0474, -0.0050] | +0.00480 [+0.00285, +0.00676] |
| random_forest | urlnet_baseline | temporal | 2024 | +0.0032 [-0.0002, +0.0067] | -0.0014 [-0.0114, +0.0093] | +0.0308 [+0.0123, +0.0499] | +0.00796 [+0.00582, +0.01009] |
| random_forest | urlnet_pwcnn | domain | 13 | +0.0128 [+0.0100, +0.0156] | +0.0247 [+0.0163, +0.0331] | +0.1042 [+0.0816, +0.1264] | +0.00245 [+0.00046, +0.00427] |
| random_forest | urlnet_pwcnn | domain | 42 | +0.0082 [+0.0059, +0.0108] | -0.0002 [-0.0105, +0.0099] | +0.0677 [+0.0510, +0.0844] | -0.00323 [-0.00530, -0.00130] |
| random_forest | urlnet_pwcnn | domain | 2024 | +0.0195 [+0.0167, +0.0224] | +0.0299 [+0.0198, +0.0410] | +0.0909 [+0.0714, +0.1098] | -0.00375 [-0.00553, -0.00206] |
| random_forest | urlnet_pwcnn | random | 13 | +0.0094 [+0.0078, +0.0112] | +0.0264 [+0.0221, +0.0306] | +0.1005 [+0.0880, +0.1132] | -0.00077 [-0.00292, +0.00130] |
| random_forest | urlnet_pwcnn | random | 42 | +0.0091 [+0.0074, +0.0110] | +0.0256 [+0.0219, +0.0296] | +0.1047 [+0.0900, +0.1177] | +0.00192 [+0.00023, +0.00374] |
| random_forest | urlnet_pwcnn | random | 2024 | +0.0070 [+0.0052, +0.0086] | +0.0186 [+0.0140, +0.0232] | +0.0553 [+0.0409, +0.0710] | -0.00276 [-0.00470, -0.00092] |
| random_forest | urlnet_pwcnn | temporal | 13 | +0.0069 [+0.0035, +0.0101] | +0.0134 [+0.0019, +0.0244] | +0.0968 [+0.0755, +0.1204] | +0.00826 [+0.00597, +0.01057] |
| random_forest | urlnet_pwcnn | temporal | 42 | -0.0178 [-0.0214, -0.0142] | -0.0773 [-0.0897, -0.0653] | -0.1077 [-0.1298, -0.0836] | +0.00953 [+0.00724, +0.01185] |
| random_forest | urlnet_pwcnn | temporal | 2024 | +0.0060 [+0.0025, +0.0096] | -0.0072 [-0.0194, +0.0051] | -0.0133 [-0.0355, +0.0071] | +0.00901 [+0.00653, +0.01148] |
