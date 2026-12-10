# Table 1 - Point estimates, 95% confidence intervals and across-seed variability

Main analysis: seed 0. 95% CI: Wilson score interval for accuracy, stratified percentile bootstrap (B=5000, 2.5-97.5 percentiles) for the other metrics.
Across-seed columns: mean / sample SD (ddof=1) / min / max of the 5 seed point estimates (seeds 0, 1, 2, 3, 4).
**Bold** metric = pre-specified primary metric (FashionMNIST: accuracy; UCI: macro-F1).

| dataset | model | metric | seed0_estimate | ci_low | ci_high | ci_width | mean_5seeds | sd_5seeds | min_5seeds | max_5seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| FashionMNIST | LogReg | **Accuracy** | 0.8406 | 0.8333 | 0.8476 | 0.0143 | 0.8418 | 0.0019 | 0.8399 | 0.8446 |
| FashionMNIST | LogReg | Macro-F1 | 0.8408 | 0.8338 | 0.8477 | 0.0138 | 0.8412 | 0.0015 | 0.8396 | 0.8435 |
| FashionMNIST | LogReg | Macro-AUC | 0.9835 | 0.9824 | 0.9846 | 0.0022 | 0.9836 | 0.0002 | 0.9833 | 0.9838 |
| FashionMNIST | LogReg | Macro-AP | 0.8966 | 0.8904 | 0.9032 | 0.0128 | 0.8969 | 0.0012 | 0.8958 | 0.8982 |
| FashionMNIST | LogReg | Cohen's kappa | 0.8229 | 0.8153 | 0.8303 | 0.0150 | 0.8242 | 0.0022 | 0.8221 | 0.8273 |
| FashionMNIST | MLP | **Accuracy** | 0.8856 | 0.8792 | 0.8917 | 0.0125 | 0.8858 | 0.0030 | 0.8808 | 0.8879 |
| FashionMNIST | MLP | Macro-F1 | 0.8859 | 0.8802 | 0.8916 | 0.0115 | 0.8857 | 0.0035 | 0.8796 | 0.8881 |
| FashionMNIST | MLP | Macro-AUC | 0.9910 | 0.9902 | 0.9917 | 0.0015 | 0.9910 | 0.0002 | 0.9907 | 0.9911 |
| FashionMNIST | MLP | Macro-AP | 0.9405 | 0.9358 | 0.9450 | 0.0093 | 0.9403 | 0.0016 | 0.9376 | 0.9418 |
| FashionMNIST | MLP | Cohen's kappa | 0.8729 | 0.8663 | 0.8797 | 0.0133 | 0.8732 | 0.0033 | 0.8676 | 0.8754 |
| UCI | LogReg | Accuracy | 0.8098 | 0.7997 | 0.8196 | 0.0199 | 0.8094 | 0.0012 | 0.8073 | 0.8105 |
| UCI | LogReg | **Macro-F1** | 0.6259 | 0.6102 | 0.6410 | 0.0308 | 0.6261 | 0.0064 | 0.6155 | 0.6323 |
| UCI | LogReg | Macro-AUC | 0.7168 | 0.6992 | 0.7337 | 0.0346 | 0.7166 | 0.0011 | 0.7152 | 0.7182 |
| UCI | LogReg | Macro-AP | 0.6793 | 0.6635 | 0.6962 | 0.0327 | 0.6789 | 0.0003 | 0.6786 | 0.6793 |
| UCI | LogReg | Cohen's kappa | 0.2810 | 0.2521 | 0.3104 | 0.0583 | 0.2809 | 0.0104 | 0.2635 | 0.2910 |
| UCI | MLP | Accuracy | 0.8162 | 0.8062 | 0.8258 | 0.0196 | 0.8161 | 0.0010 | 0.8150 | 0.8175 |
| UCI | MLP | **Macro-F1** | 0.6846 | 0.6690 | 0.6992 | 0.0301 | 0.6831 | 0.0016 | 0.6810 | 0.6846 |
| UCI | MLP | Macro-AUC | 0.7727 | 0.7582 | 0.7878 | 0.0295 | 0.7708 | 0.0018 | 0.7682 | 0.7727 |
| UCI | MLP | Macro-AP | 0.7206 | 0.7055 | 0.7366 | 0.0311 | 0.7188 | 0.0013 | 0.7170 | 0.7206 |
| UCI | MLP | Cohen's kappa | 0.3775 | 0.3485 | 0.4065 | 0.0581 | 0.3749 | 0.0025 | 0.3722 | 0.3775 |
