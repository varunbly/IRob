# Feedback-gain sweep (figure-8)

KP = w^2, KD = 2 w. End-effector RMSE in mm after the first loop; learned models: mean of 3 seeds.

## Nominal (period 3.5 s)

| Model | w = 10 | w = 7 | w = 4 | w = 2 | w = 1 |
|---|---:|---:|---:|---:|---:|
| Analytical (URDF) | 86 | 82 | 79 | 79 | 79 |
| Analytical (full) | 0.125 | 0.207 | 0.47 | 1.06 | 1.83 |
| Black-box MLP | 0.663 | 1.17 | 2.7 | 7.04 | 18.4 |
| Black-box MLP (10k) | 0.69 | 1.29 | 3.29 | 9.58 | 23.2 |
| DeLaN | 0.368 | 0.698 | 2 | 7.78 | 36 |
| DeLaN + stick-slip friction | 0.271 | 0.532 | 1.55 | 6.16 | 27.5 |

## Fast (period 1.8 s)

| Model | w = 10 | w = 7 | w = 4 | w = 2 | w = 1 |
|---|---:|---:|---:|---:|---:|
| Analytical (URDF) | 82.2 | 79.1 | 79.2 | 79.5 | 79.4 |
| Analytical (full) | 0.426 | 0.618 | 0.964 | 1.67 | 3.81 |
| Black-box MLP | 1.79 | 2.82 | 5.55 | 13 | 45.2 |
| Black-box MLP (10k) | 2.06 | 3.71 | 9.5 | 29.2 | 73 |
| DeLaN | 0.767 | 1.12 | 2.06 | 5.38 | 20.4 |
| DeLaN + stick-slip friction | 0.549 | 0.819 | 1.5 | 4.22 | 16.2 |

## Time per control step (one inverse-dynamics call, CPU, one thread)

| Model | ms |
|---|---:|
| Analytical (URDF) | 24.859 |
| Analytical (full) | 25.595 |
| Black-box MLP | 0.091 |
| Black-box MLP (10k) | 0.086 |
| DeLaN | 2.945 |
| DeLaN + stick-slip friction | 2.870 |
