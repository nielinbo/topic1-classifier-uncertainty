# Table 2 - Paired comparisons of the two classifiers

A = LogReg (reference), B = MLP, **Delta = metric(MLP) - metric(LogReg)  (B - A)**. Positive Delta means the MLP is better.
Methods: accuracy = exact two-sided McNemar (b = B correct & A wrong, c = A correct & B wrong, statistic = continuity-corrected chi-square); macro_f1 / macro_ap = paired stratified bootstrap (B=5000; CI = 2.5-97.5 percentiles of the B-A replicates; p = 2*min(mean(Delta*<=0), mean(Delta*>=0))); macro_auc: UCI = DeLong (statistic = z in the B-A direction; CI from the paired bootstrap), FashionMNIST = paired bootstrap (10 one-vs-rest DeLong tests are listed one by one as sensitivity - the p-values are never averaged).
Holm: family = {accuracy, macro_f1, macro_auc, macro_ap} at seed 0 only (m = 4). Seeds 1-4 repeat the analysis as a training-seed sensitivity analysis and carry no multiplicity adjustment (blank).
Italic metric labels = sensitivity rows (alternative method / per-class decomposition), not part of the primary family.

| dataset | metric | seed | delta | ci_low | ci_high | b | c | method | statistic | p_raw | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FashionMNIST | accuracy | 0 | 0.0450 | 0.0390 | 0.0510 | 718 | 268 | McNemar exact | 204.463 | 4.66e-48 | 1.86e-47 |
| FashionMNIST | accuracy | 1 | 0.0440 | 0.0382 | 0.0500 | 701 | 261 | McNemar exact | 200.334 | 3.94e-47 |  |
| FashionMNIST | accuracy | 2 | 0.0470 | 0.0410 | 0.0531 | 731 | 261 | McNemar exact | 221.735 | 4.00e-52 |  |
| FashionMNIST | accuracy | 3 | 0.0362 | 0.0306 | 0.0419 | 604 | 242 | McNemar exact | 154.044 | 1.81e-36 |  |
| FashionMNIST | accuracy | 4 | 0.0480 | 0.0417 | 0.0542 | 754 | 274 | McNemar exact | 223.192 | 2.16e-52 |  |
| FashionMNIST | macro_f1 | 0 | 0.0451 | 0.0391 | 0.0512 |  |  | paired bootstrap |  | 0.0002 | 0.0006 |
| FashionMNIST | macro_f1 | 1 | 0.0458 | 0.0398 | 0.0517 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_f1 | 2 | 0.0476 | 0.0415 | 0.0535 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_f1 | 3 | 0.0360 | 0.0304 | 0.0418 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_f1 | 4 | 0.0480 | 0.0420 | 0.0544 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_auc | 0 | 0.0075 | 0.0067 | 0.0083 |  |  | paired bootstrap |  | 0.0002 | 0.0006 |
| FashionMNIST | macro_auc | 1 | 0.0073 | 0.0066 | 0.0081 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_auc | 2 | 0.0076 | 0.0068 | 0.0085 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_auc | 3 | 0.0070 | 0.0063 | 0.0077 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_auc | 4 | 0.0078 | 0.0070 | 0.0087 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_ap | 0 | 0.0439 | 0.0392 | 0.0483 |  |  | paired bootstrap |  | 0.0002 | 0.0006 |
| FashionMNIST | macro_ap | 1 | 0.0426 | 0.0380 | 0.0469 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_ap | 2 | 0.0460 | 0.0413 | 0.0505 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_ap | 3 | 0.0394 | 0.0351 | 0.0435 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | macro_ap | 4 | 0.0450 | 0.0400 | 0.0498 |  |  | paired bootstrap |  | 0.0002 |  |
| FashionMNIST | *macro_auc [DeLong ovr: T-shirt/top]* | 0 | 0.0068 |  |  |  |  | DeLong one-vs-rest (T-shirt/top) | 6.477 | 9.35e-11 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Trouser]* | 0 | 0.0016 |  |  |  |  | DeLong one-vs-rest (Trouser) | 2.548 | 0.0108 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Pullover]* | 0 | 0.0114 |  |  |  |  | DeLong one-vs-rest (Pullover) | 8.848 | 8.92e-19 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Dress]* | 0 | 0.0061 |  |  |  |  | DeLong one-vs-rest (Dress) | 7.800 | 6.17e-15 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Coat]* | 0 | 0.0091 |  |  |  |  | DeLong one-vs-rest (Coat) | 8.376 | 5.47e-17 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Sandal]* | 0 | 0.0015 |  |  |  |  | DeLong one-vs-rest (Sandal) | 6.442 | 1.18e-10 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Shirt]* | 0 | 0.0322 |  |  |  |  | DeLong one-vs-rest (Shirt) | 13.248 | 4.66e-40 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Sneaker]* | 0 | 0.0019 |  |  |  |  | DeLong one-vs-rest (Sneaker) | 6.407 | 1.49e-10 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Bag]* | 0 | 0.0042 |  |  |  |  | DeLong one-vs-rest (Bag) | 3.779 | 0.0002 |  |
| FashionMNIST | *macro_auc [DeLong ovr: Ankle boot]* | 0 | 0.0001 |  |  |  |  | DeLong one-vs-rest (Ankle boot) | 0.163 | 0.8708 |  |
| FashionMNIST | *macro_auc [DeLong ovr: min p]* | 0 |  |  |  |  |  | min of 10 per-class DeLong p-values (sensitivity; p-values are never averaged) |  | 4.66e-40 |  |
| FashionMNIST | *macro_auc [DeLong ovr: #p<0.05]* | 0 |  |  |  |  |  | count of 10 per-class DeLong tests with p<0.05 (sensitivity) | 9 |  |  |
| UCI | accuracy | 0 | 0.0063 | 0.0008 | 0.0118 | 185 | 147 | McNemar exact | 4.123 | 0.0421 | 0.0421 |
| UCI | accuracy | 1 | 0.0058 | 0.0003 | 0.0115 | 181 | 146 | McNemar exact | 3.535 | 0.0599 |  |
| UCI | accuracy | 2 | 0.0102 | 0.0043 | 0.0158 | 188 | 127 | McNemar exact | 11.429 | 0.0007 |  |
| UCI | accuracy | 3 | 0.0063 | 0.0007 | 0.0118 | 177 | 139 | McNemar exact | 4.332 | 0.0372 |  |
| UCI | accuracy | 4 | 0.0048 | -0.0007 | 0.0102 | 163 | 134 | McNemar exact | 2.640 | 0.1041 |  |
| UCI | macro_f1 | 0 | 0.0587 | 0.0467 | 0.0704 |  |  | paired bootstrap |  | 0.0002 | 0.0006 |
| UCI | macro_f1 | 1 | 0.0549 | 0.0433 | 0.0672 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_f1 | 2 | 0.0655 | 0.0538 | 0.0773 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_f1 | 3 | 0.0558 | 0.0442 | 0.0674 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_f1 | 4 | 0.0498 | 0.0392 | 0.0611 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_auc | 0 | 0.0559 | 0.0434 | 0.0683 |  |  | DeLong | 8.654 | 4.96e-18 | 1.98e-17 |
| UCI | macro_auc | 1 | 0.0526 | 0.0398 | 0.0655 |  |  | DeLong | 8.137 | 4.04e-16 |  |
| UCI | macro_auc | 2 | 0.0559 | 0.0430 | 0.0691 |  |  | DeLong | 8.380 | 5.29e-17 |  |
| UCI | macro_auc | 3 | 0.0546 | 0.0413 | 0.0681 |  |  | DeLong | 8.159 | 3.39e-16 |  |
| UCI | macro_auc | 4 | 0.0520 | 0.0401 | 0.0639 |  |  | DeLong | 8.412 | 4.03e-17 |  |
| UCI | macro_ap | 0 | 0.0414 | 0.0321 | 0.0503 |  |  | paired bootstrap |  | 0.0002 | 0.0006 |
| UCI | macro_ap | 1 | 0.0400 | 0.0314 | 0.0491 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_ap | 2 | 0.0403 | 0.0316 | 0.0490 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_ap | 3 | 0.0384 | 0.0295 | 0.0474 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | macro_ap | 4 | 0.0395 | 0.0307 | 0.0484 |  |  | paired bootstrap |  | 0.0002 |  |
| UCI | *macro_auc [paired bootstrap sens]* | 0 | 0.0559 | 0.0434 | 0.0683 |  |  | paired bootstrap (sensitivity; main method = DeLong) |  | 0.0002 |  |
