# Tracking of four paths

Computed torque, KP = 49, KD = 14, 100 Hz, errors after the first loop. Learned models: mean of 3 seeds (min-max).

## Nominal (period 3.5 s)

End-effector RMSE (mm)

| Model | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| Analytical (URDF) | 82 | 79.1 | 88.3 | 82 |
| Analytical (full) | 0.207 | 0.425 | 0.44 | 0.42 |
| Black-box MLP | 1.17 (0.866-1.46) | 1.39 (0.786-1.9) | 1.43 (0.953-1.71) | 0.838 (0.649-0.979) |
| Black-box MLP (10k) | 1.29 (1.04-1.53) | 1.08 (0.587-1.54) | 1.11 (0.582-1.66) | 0.808 (0.711-0.988) |
| DeLaN | 0.698 (0.55-0.924) | 0.863 (0.593-1.16) | 0.885 (0.691-1.13) | 0.938 (0.83-1.12) |

Feedforward torque RMSE along the reference (N m)

| Model | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| Analytical (URDF) | 0.373 | 0.15 | 0.191 | 0.127 |
| Analytical (full) | 0.0157 | 0.0107 | 0.0193 | 0.0125 |
| Black-box MLP | 0.0236 (0.0202-0.0292) | 0.0238 (0.019-0.0278) | 0.0294 (0.0244-0.0326) | 0.0177 (0.0139-0.0205) |
| Black-box MLP (10k) | 0.0199 (0.0179-0.023) | 0.0202 (0.0144-0.024) | 0.0275 (0.0213-0.0334) | 0.016 (0.0144-0.0182) |
| DeLaN | 0.0177 (0.017-0.0183) | 0.0138 (0.0127-0.0148) | 0.0209 (0.0203-0.0216) | 0.0146 (0.014-0.0153) |

Reference states outside the training data

| | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| position outside training range | 34 % | 41 % | 34 % | 20 % |
| speed above training maximum | 0 % | 0 % | 0 % | 0 % |

## Fast (period 1.8 s)

End-effector RMSE (mm)

| Model | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| Analytical (URDF) | 79.1 | 77.8 | 91.2 | 82.3 |
| Analytical (full) | 0.618 | 0.245 | 0.386 | 0.247 |
| Black-box MLP | 2.82 (2.48-3.42) | 1.69 (1.16-2.05) | 2.31 (1.88-2.56) | 0.633 (0.433-0.813) |
| Black-box MLP (10k) | 3.71 (2.4-4.55) | 2.04 (1.95-2.1) | 1.94 (1.76-2.07) | 0.813 (0.666-0.97) |
| DeLaN | 1.12 (1.01-1.25) | 0.792 (0.662-1) | 0.756 (0.642-0.894) | 0.786 (0.674-0.999) |

Feedforward torque RMSE along the reference (N m)

| Model | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| Analytical (URDF) | 1.36 | 0.432 | 0.623 | 0.312 |
| Analytical (full) | 0.0233 | 0.0108 | 0.0216 | 0.0152 |
| Black-box MLP | 0.0769 (0.0674-0.0915) | 0.0314 (0.0266-0.037) | 0.0408 (0.0396-0.0416) | 0.0172 (0.0125-0.0207) |
| Black-box MLP (10k) | 0.0632 (0.043-0.0821) | 0.0287 (0.0249-0.0353) | 0.0353 (0.0322-0.0405) | 0.015 (0.0144-0.0158) |
| DeLaN | 0.0334 (0.032-0.0358) | 0.0154 (0.0141-0.0162) | 0.0242 (0.0235-0.0248) | 0.0167 (0.0162-0.0175) |

Reference states outside the training data

| | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| position outside training range | 33 % | 41 % | 34 % | 21 % |
| speed above training maximum | 56 % | 0 % | 0 % | 0 % |
