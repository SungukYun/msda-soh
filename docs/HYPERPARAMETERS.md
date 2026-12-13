# Loss weights for the reported models

The training command `python src/train_ours.py --suite final` uses the following coefficients for all four batteries and all five seeds in each target condition.

| Target | Configuration | Feature alignment | Domain classification |
| --- | --- | ---: | ---: |
| C1 | `align_0.005` | 0.005 | 0.05 |
| C2 | `align_0.01` | 0.01 | 0.05 |
| C3 | `lambda_0.01` | 0.01 | 0.01 |

The feature alignment coefficient weights the mean distance from each first-source feature to its nearest target feature in the batch. The domain classification coefficient weights the positive cross-entropy term in the shared encoder's objective.

See [configurations.py](../src/configurations.py) for the configuration names used by the training and evaluation scripts.
