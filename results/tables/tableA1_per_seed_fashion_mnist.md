# Table A1 - Per-seed point estimates and 95% CIs (FashionMNIST)

FashionMNIST: each row is one (model, training seed); all seeds are evaluated on the same frozen test set. The seed-0 rows of both models are the main analysis reported in Table 1.
95% CI: Wilson score interval for accuracy, stratified percentile bootstrap (B=5000, 2.5-97.5%) for the other metrics. These intervals reflect test-sample sampling uncertainty only; they do not include retraining randomness.
**Bold** value = primary metric for this dataset (Accuracy).

| dataset | model | seed | Accuracy (95% CI) | Macro-F1 (95% CI) | Macro-AUC (95% CI) | Macro-AP (95% CI) | Cohen's kappa (95% CI) |
|---|---|---|---|---|---|---|---|
| FashionMNIST | LogReg | 0 | **0.8406** [0.8333, 0.8476] | 0.8408 [0.8338, 0.8477] | 0.9835 [0.9824, 0.9846] | 0.8966 [0.8904, 0.9032] | 0.8229 [0.8153, 0.8303] |
| FashionMNIST | LogReg | 1 | **0.8430** [0.8357, 0.8500] | 0.8414 [0.8345, 0.8482] | 0.9838 [0.9827, 0.9849] | 0.8981 [0.8918, 0.9045] | 0.8256 [0.8180, 0.8331] |
| FashionMNIST | LogReg | 2 | **0.8409** [0.8336, 0.8479] | 0.8405 [0.8340, 0.8472] | 0.9835 [0.9824, 0.9846] | 0.8958 [0.8895, 0.9022] | 0.8232 [0.8159, 0.8304] |
| FashionMNIST | LogReg | 3 | **0.8446** [0.8374, 0.8516] | 0.8435 [0.8368, 0.8501] | 0.9837 [0.9826, 0.9847] | 0.8982 [0.8922, 0.9045] | 0.8273 [0.8199, 0.8346] |
| FashionMNIST | LogReg | 4 | **0.8399** [0.8326, 0.8470] | 0.8396 [0.8330, 0.8464] | 0.9833 [0.9822, 0.9844] | 0.8959 [0.8898, 0.9022] | 0.8221 [0.8146, 0.8298] |
| FashionMNIST | MLP | 0 | **0.8856** [0.8792, 0.8917] | 0.8859 [0.8802, 0.8916] | 0.9910 [0.9902, 0.9917] | 0.9405 [0.9358, 0.9450] | 0.8729 [0.8663, 0.8797] |
| FashionMNIST | MLP | 1 | **0.8870** [0.8806, 0.8931] | 0.8872 [0.8810, 0.8930] | 0.9911 [0.9903, 0.9918] | 0.9408 [0.9361, 0.9455] | 0.8744 [0.8680, 0.8811] |
| FashionMNIST | MLP | 2 | **0.8879** [0.8816, 0.8939] | 0.8881 [0.8823, 0.8940] | 0.9911 [0.9903, 0.9919] | 0.9418 [0.9373, 0.9464] | 0.8754 [0.8689, 0.8820] |
| FashionMNIST | MLP | 3 | **0.8808** [0.8743, 0.8870] | 0.8796 [0.8733, 0.8854] | 0.9907 [0.9899, 0.9914] | 0.9376 [0.9328, 0.9424] | 0.8676 [0.8610, 0.8742] |
| FashionMNIST | MLP | 4 | **0.8879** [0.8816, 0.8939] | 0.8876 [0.8814, 0.8936] | 0.9911 [0.9904, 0.9919] | 0.9409 [0.9364, 0.9456] | 0.8754 [0.8690, 0.8819] |
