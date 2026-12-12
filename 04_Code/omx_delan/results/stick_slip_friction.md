# DeLaN with a stick-slip friction law

Median of 3 seeds (tracking: mean).

## Friction law

In the sticking samples MuJoCo's friction torque is f = a qd + b qdd (least squares on the test set):

| Joint | sticking samples | a (data) | b (data) | R^2 | a (learned, mean) | b (learned, mean) | F_c (learned) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.8 % | 101.9 | 0.968 | 1.0000 | 6.7 | 0.062 | 0.0980 |
| 2 | 1.4 % | 107.7 | 1.024 | 1.0000 | 8.5 | 0.081 | 0.0990 |
| 3 | 2.0 % | 99.6 | 0.947 | 1.0000 | 8.4 | 0.078 | 0.0986 |
| 4 | 1.5 % | 95.1 | 0.903 | 1.0000 | 8.2 | 0.076 | 0.0989 |

Friction torque against MuJoCo's, test set, seed 0 (N m RMSE): DeLaN (tanh) 0.0167, DeLaN + stick-slip friction 0.0094

## One-step torque RMSE (N m)

| Model | 40,000 samples | beyond training speed (40,000) |
|---|---:|---:|
| Black-box MLP (10k) | 0.0146 | 0.0335 |
| DeLaN | 0.0173 | 0.0242 |
| DeLaN + stick-slip friction | 0.0102 | 0.0144 |
| Analytical (full) | 0.0167 | 0.0198 |

## One-step acceleration RMSE, 40,000 samples (rad/s^2)

| Model | test | beyond training speed |
|---|---:|---:|
| Black-box MLP (10k) | 0.115 | 0.380 |
| DeLaN | 0.160 | 0.223 |
| DeLaN + stick-slip friction | 0.064 | 0.119 |
| Analytical (full) | 0.157 | 0.187 |

## Rollout RMSE at 2 s (rad) and tracking RMSE (mm), 40,000 samples

| Model | rollout, test | rollout, fast | tracking, Figure-8 | tracking, Figure-8 fast | tracking, Square |
|---|---:|---:|---:|---:|---:|
| Black-box MLP (10k) | 0.177 | 0.575 | 1.29 | 3.71 | 1.11 |
| DeLaN | 0.116 | 0.262 | 0.698 | 1.12 | 0.885 |
| DeLaN + stick-slip friction | 0.089 | 0.226 | 0.532 | 0.819 | 0.589 |
| Analytical (full) | - | - | 0.207 | 0.618 | 0.44 |
