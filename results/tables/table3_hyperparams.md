# Table 3 - Hyper-parameter selection (seed 0, validation loss)

Grid: lr in {0.001, 0.003} x weight_decay in {0, 0.0001}.
Selection rule: lowest validation loss at seed 0; ties broken by smaller lr, then smaller weight_decay. The test set was never used. The selected configuration is reused for all 5 seeds.
val_loss is the best (early-stopped) validation loss; best_epoch / epochs_run are epoch counts; train_time_sec is training+validation wall-clock time.

| dataset | model | lr | weight_decay | val_loss | val_acc | best_epoch | epochs_run | train_time_sec | selected |
|---|---|---|---|---|---|---|---|---|---|
| FashionMNIST | LogReg | 0.001 | 0.0000 | 0.4152 | 0.8528 | 14 | 19 | 16.8 | **yes** |
| FashionMNIST | LogReg | 0.001 | 0.0001 | 0.4153 | 0.8527 | 14 | 19 | 14.6 | no |
| FashionMNIST | LogReg | 0.003 | 0.0000 | 0.4302 | 0.8485 | 10 | 15 | 10.0 | no |
| FashionMNIST | LogReg | 0.003 | 0.0001 | 0.4296 | 0.8486 | 10 | 15 | 9.2 | no |
| FashionMNIST | MLP | 0.001 | 0.0000 | 0.2965 | 0.8968 | 14 | 19 | 21.8 | **yes** |
| FashionMNIST | MLP | 0.001 | 0.0001 | 0.2978 | 0.8950 | 14 | 19 | 21.5 | no |
| FashionMNIST | MLP | 0.003 | 0.0000 | 0.3177 | 0.8844 | 5 | 10 | 10.8 | no |
| FashionMNIST | MLP | 0.003 | 0.0001 | 0.3199 | 0.8847 | 5 | 10 | 10.5 | no |
| UCI | LogReg | 0.001 | 0.0000 | 0.4641 | 0.8023 | 33 | 38 | 9.5 | no |
| UCI | LogReg | 0.001 | 0.0001 | 0.4641 | 0.8023 | 33 | 38 | 8.6 | no |
| UCI | LogReg | 0.003 | 0.0000 | 0.4638 | 0.8023 | 21 | 26 | 5.9 | **yes** |
| UCI | LogReg | 0.003 | 0.0001 | 0.4639 | 0.8027 | 21 | 26 | 6.1 | no |
| UCI | MLP | 0.001 | 0.0000 | 0.4260 | 0.8200 | 22 | 27 | 10.4 | **yes** |
| UCI | MLP | 0.001 | 0.0001 | 0.4266 | 0.8227 | 22 | 27 | 8.9 | no |
| UCI | MLP | 0.003 | 0.0000 | 0.4261 | 0.8200 | 8 | 13 | 4.1 | no |
| UCI | MLP | 0.003 | 0.0001 | 0.4266 | 0.8213 | 9 | 14 | 4.4 | no |
