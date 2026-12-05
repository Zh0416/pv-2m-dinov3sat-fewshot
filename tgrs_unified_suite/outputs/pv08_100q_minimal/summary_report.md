# CorePV-Minimal on PV08_Ground

100 queries, 100 sites, 35 small targets. Locked Step 2 episodes.

Split-lock SHA-256: `7dd7712af94b877430da38e4a8fb1a8252ef41b540d0a73a731e30789ed07763`.

Device: NVIDIA GeForce RTX 3050 Ti Laptop GPU. CPU refinement workers: 4.

Metrics average within sites and then across sites and episodes. Inference wall time excluding DINO extraction and metric computation. Shared preparation is amortized across all query-episode predictions. CPU post-processing uses the same worker count for all methods.

## K=1 (5 episodes)

| Method | Dice | IoU | BF1@1 | BF1@2 | Prec | Rec | Sm<5R | ms/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ref_Old_S7_Full | 0.7812 | 0.6951 | 0.2942 | 0.4175 | 0.7198 | 0.9289 | 0.8634 | 291.33 |
| Min_M1_Only | 0.7824 | 0.7110 | 0.2820 | 0.4321 | 0.8715 | 0.7459 | 0.6498 | 49.58 |
| Min_M1_M2 | 0.7949 | 0.7299 | 0.3335 | 0.4909 | 0.8581 | 0.7802 | 0.6744 | 53.61 |
| Min_Full_PBDC | 0.8071 | 0.7466 | 0.4079 | 0.5618 | 0.8592 | 0.7968 | 0.6914 | 147.22 |
| Min_M1_M2_GF | 0.7791 | 0.7196 | 0.3867 | 0.5268 | 0.8455 | 0.7746 | 0.6469 | 86.25 |
| Min_Full_PBDC - Ref_Old_S7_Full | +0.0260 | +0.0515 | +0.1137 | +0.1443 | +0.1394 | -0.1321 | -0.1720 | -144.12 |

Mean calibration: mu_fg = 0.62908, mu_bg = 0.15532, b = 0.39220, T = 0.17087. M2 triggered on 72.0% of queries.

## K=3 (5 episodes)

| Method | Dice | IoU | BF1@1 | BF1@2 | Prec | Rec | Sm<5R | ms/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ref_Old_S7_Full | 0.8606 | 0.8013 | 0.4531 | 0.6213 | 0.8552 | 0.8951 | 0.8095 | 235.08 |
| Min_M1_Only | 0.8349 | 0.7722 | 0.3625 | 0.5326 | 0.8738 | 0.8290 | 0.7253 | 75.59 |
| Min_M1_M2 | 0.8439 | 0.7849 | 0.3858 | 0.5601 | 0.8598 | 0.8581 | 0.7557 | 80.50 |
| Min_Full_PBDC | 0.8510 | 0.7953 | 0.4522 | 0.6148 | 0.8631 | 0.8664 | 0.7634 | 173.70 |
| Min_M1_M2_GF | 0.8404 | 0.7843 | 0.4319 | 0.5843 | 0.8498 | 0.8645 | 0.7512 | 111.21 |
| Min_Full_PBDC - Ref_Old_S7_Full | -0.0097 | -0.0060 | -0.0008 | -0.0064 | +0.0080 | -0.0288 | -0.0461 | -61.38 |

Mean calibration: mu_fg = 0.52997, mu_bg = 0.17177, b = 0.35087, T = 0.12919. M2 triggered on 88.0% of queries.

## K=5 (5 episodes)

| Method | Dice | IoU | BF1@1 | BF1@2 | Prec | Rec | Sm<5R | ms/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ref_Old_S7_Full | 0.8635 | 0.8067 | 0.4525 | 0.6192 | 0.8529 | 0.9039 | 0.8158 | 232.72 |
| Min_M1_Only | 0.8530 | 0.7930 | 0.3786 | 0.5564 | 0.8701 | 0.8587 | 0.7398 | 102.64 |
| Min_M1_M2 | 0.8586 | 0.8011 | 0.3913 | 0.5679 | 0.8558 | 0.8839 | 0.7697 | 107.76 |
| Min_Full_PBDC | 0.8636 | 0.8091 | 0.4561 | 0.6179 | 0.8594 | 0.8889 | 0.7739 | 201.43 |
| Min_M1_M2_GF | 0.8550 | 0.7988 | 0.4256 | 0.5785 | 0.8471 | 0.8894 | 0.7664 | 138.43 |
| Min_Full_PBDC - Ref_Old_S7_Full | +0.0002 | +0.0024 | +0.0036 | -0.0013 | +0.0065 | -0.0150 | -0.0419 | -31.29 |

Mean calibration: mu_fg = 0.48520, mu_bg = 0.16470, b = 0.32495, T = 0.11560. M2 triggered on 91.0% of queries.
