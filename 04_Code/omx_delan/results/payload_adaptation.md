# Payload adaptation (100 g, 800 samples = 8 s of data, 1000 fine-tuning steps)

| Model | One-step torque RMSE, payload test (N m) | EE RMSE Figure-8 (mm) | EE RMSE Vertical circle (mm) | EE RMSE Rounded square (mm) | EE RMSE Horizontal circle (mm) | Fine-tuning time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Analytical (full) | 0.178 | 20 | 19.3 | 19.9 | 22.4 | - |
| Analytical, payload known | 0.0177 | 0.192 | 0.385 | 0.397 | 0.375 | - |
| Black-box MLP (10k) | 0.179 (0.18-0.18) | 19 (19-19) | 18.7 (18-19) | 18.8 (18-19) | 22.4 (22-23) | - |
| Black-box MLP (10k), adapted | 0.0424 (0.04-0.046) | 3.41 (2.8-4.3) | 2.05 (1.5-2.8) | 3.13 (2.6-3.8) | 2.65 (2.6-2.7) | 2 |
| Black-box MLP, adapted | 0.0465 (0.045-0.049) | 3.47 (3.1-3.8) | 2.35 (2.2-2.5) | 3.63 (3.4-3.8) | 2.36 (2-2.5) | 3 |
| DeLaN | 0.177 (0.18-0.18) | 20.3 (20-21) | 19.7 (19-20) | 20.2 (20-20) | 22.7 (23-23) | - |
| DeLaN, adapted V(q) only | 0.0399 (0.039-0.041) | 2.21 (2.1-2.3) | 2.52 (2.3-2.8) | 2.28 (2.1-2.5) | 2.35 (2.1-2.5) | 10 |
| DeLaN, adapted all | 0.0339 (0.033-0.034) | 2.25 (2-2.5) | 2.68 (2.3-3) | 2.47 (2.1-2.7) | 2.31 (2.2-2.4) | 10 |
