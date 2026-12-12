# Deep Lagrangian Networks for Computed-Torque Control of the OpenMANIPULATOR-X

Robotics (ECE670/CSE633) course project, Group 9.

We learn the dynamics of the four arm joints of the OpenMANIPULATOR-X in MuJoCo with a
Deep Lagrangian Network (DeLaN) that has a learned friction model, and compare it with
black-box MLPs and with the analytical Euler-Lagrange model. Each model then drives a
computed-torque controller that tracks an end-effector figure-8.

All numbers below come from `results/summary.md`, which `scripts/07_summary.py` writes.

## Setup

Python 3.10 to 3.12 (dm_control does not install on 3.13).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MUJOCO_GL=egl        # only needed for rendering on a machine without a display
```

On Windows or macOS leave `MUJOCO_GL` unset. On Colab, `pip install -r requirements.txt` and
`MUJOCO_GL=egl` are enough.

## Reproducing everything

`./run_all.sh` runs every step in order (about 40 minutes on 2 CPU cores, no GPU needed).
The individual commands:

| Step | Command | Output |
|---|---|---|
| Datasets | `python scripts/02_generate_data.py` | `data/*.npz`, `data/summary.json` |
| Simulation checks, analytical model validation | `python scripts/01_sanity_checks.py` | `results/sanity.json`, **Fig. 1** |
| Training (4 sizes x 3 seeds x 5 networks) | `python scripts/03_train.py` | `weights/*.pt` and `.json` |
| Open-loop evaluation | `python scripts/04_open_loop.py` | `results/open_loop.json`, **Fig. 2 to 7** |
| Closed-loop task | `python scripts/05_closed_loop.py` | `results/closed_loop.json`, **Fig. 8, 9** |
| Demonstration video | `python scripts/06_render_demo.py` | `figures/demo_delan.mp4`, **Fig. 10** |
| All numbers as tables | `python scripts/07_summary.py` | `results/summary.md` |
| Four paths, nominal and fast, feedforward-error diagnostic | `python scripts/08_trajectories.py` | `results/trajectories.md`, **Fig. 11 to 13** |
| Inertia without the armature | `python scripts/09_inertia.py` | `results/inertia.json`, **Fig. 7b** |
| Payload adaptation from 8 s of data | `python scripts/10_payload_adaptation.py` | `results/payload_adaptation.md`, **Fig. 14** |
| DeLaN with a stick-slip friction law (trains 12 networks) | `python scripts/11_stick_slip_friction.py` | `weights/delansf_*`, `results/stick_slip_friction.md`, **Fig. 16** |
| Feedback-gain sweep and time per control step | `python scripts/12_gain_sweep.py` | `results/gain_sweep.md`, **Fig. 15** |
| Live demo (trained weights, under a minute) | `python scripts/demo.py --shape square` | printed tables, `figures/demo_*.png` |
| MLP controller videos, DeLaN overlaid (about 5 minutes) | `python scripts/13_render_mlp_demo.py . figures/mlp_demo` | `figures/mlp_demo/mlp_*.mp4` |

`python scripts/03_train.py --quick` trains only the full-data, seed-0 networks (about 3 minutes).

| Figure | File | Shows |
|---|---|---|
| 1 | `fig01_analytical_validation` | Analytical inverse dynamics against `mj_inverse` on a test trajectory |
| 2 | `fig02_one_step_error` | One-step torque and acceleration error, in and outside the training range |
| 3 | `fig03_rollout_error` | Multi-step rollout error against horizon |
| 4 | `fig04_rollout_example` | One 2 s rollout, all joints |
| 5 | `fig05_data_efficiency` | Errors against training-set size |
| 6 | `fig06_energy` | Energy drift, undamped and with friction |
| 7 | `fig07_identified_parameters` | Learned inertia matrix, gravity torque and friction against MuJoCo |
| 8 | `fig08_tracking_paths` | End-effector paths under computed-torque control |
| 9 | `fig09_tracking_metrics` | Tracking error and torque effort per model and case |
| 10 | `fig10_frames` | Rendered frames of the arm tracking the figure-8 |
| 7b | `fig07b_inertia_without_armature` | Learned M(q) with the rotor armature removed, and its error against data |
| 11 | `fig11_trajectory_paths` | End-effector paths of four shapes at nominal speed |
| 12 | `fig12_trajectory_errors` | Tracking error per path and model, nominal and fast |
| 13 | `fig13_feedforward_vs_tracking` | Tracking error against the model's torque error along the path |
| 14 | `fig14_payload_adaptation` | Tracking with an unknown payload before and after fine-tuning |
| 15 | `fig15_gain_sweep` | Tracking error as the feedback gains are reduced |
| 16 | `fig16_stick_slip_friction` | Learned stick-slip friction, its one-step error and tracking |

Every figure is saved as PNG and PDF in `figures/`.

## Layout

```
omx/sim.py          builds the torque-actuated model, wraps dm_control Physics
omx/lagrangian.py   Euler-Lagrange equations by autodiff; AnalyticalArm and DeLaN
omx/nets.py         black-box MLPs, training loop, loading weights
omx/data.py         excitation trajectories and dataset generation
omx/evaluate.py     model registry, rollouts, error metrics
omx/control.py      four end-effector paths (inverse kinematics), computed-torque controller
omx/plotting.py     figure style
scripts/            the numbered steps above
models/             generated MuJoCo XML files
third_party/        ROBOTIS OpenMANIPULATOR-X model (unchanged)
data/ weights/ results/ figures/
```

## The system

- **Model.** `third_party/robotis_open_manipulator_x` from ROBOTIS, unchanged. `omx/sim.py`
  writes a modified copy to `models/omx_torque.xml`.
- **Actuation.** The four position servos are replaced by torque motors with gear 1 and a limit
  of 4.1 N m (the force range of the original servos). Action = joint torque.
- **Gripper.** Held closed by locking the two finger slides at -0.01 m, so the arm has exactly
  four degrees of freedom. The fingers weigh 1 g each. Against the model that keeps the finger
  joints and their servo, the arm accelerations differ by at most 3e-6 (relative).
- **Friction and armature.** Left as in the ROBOTIS model: friction loss 0.1 N m and rotor
  armature 0.1 kg m^2 on every arm joint, no viscous damping. The armature is 95 % of the
  diagonal of M(q), so the link parameters alone are a poor model of this arm.
- **Timing.** MuJoCo step 2 ms, Euler integrator. Control and logging at 100 Hz: the torque is
  held for 5 steps.

## Models

1. **Analytical (URDF)**: Euler-Lagrange model with the link masses, centres of mass and
   inertia tensors only.
2. **Analytical (full)**: the same plus armature and friction. Friction is modelled as
   F_c tanh(qd / 0.02).
3. **Black-box MLP**: two networks with 3 hidden layers of 128 ReLU units (35,716 parameters
   each). Forward: (cos q, sin q, qd, tau) to qdd. Inverse: (cos q, sin q, qd, qdd) to tau.
4. **Black-box MLP (10k)**: the same with 66 units per layer (10,234 parameters each), so each
   network has the same size as DeLaN. This rules out network size as the reason for DeLaN's
   results.
5. **DeLaN**: M(q) = L(q) L(q)^T + eps I and V(q) from two networks with 2 hidden layers of 64
   softplus units, plus friction D qd + F_c tanh(qd / 0.02) with D, F_c >= 0 learned per joint
   (10,195 parameters). One network gives both the inverse and the forward dynamics.

The analytical model and DeLaN share one piece of code (`LagrangianModel`): given M(q) and V(q)
it forms tau = M qdd + Mdot qd - d/dq(1/2 qd^T M qd - V) + friction by automatic
differentiation. They differ only in where M and V come from.

Training: Adam, learning rate 2e-3 with cosine decay, 10,000 steps, batch 256, seeds 0, 1, 2.
The weights with the lowest validation loss are kept. DeLaN's loss is the standardised torque
error plus the standardised acceleration error; each MLP is trained on its own direction.

## Data

A PD controller (gains 30 and 3, no model knowledge) tracks random sums of three sinusoids per
joint, inside 80 % of each joint range and below 2.5 rad/s, with random torques (std 0.4 N m,
held 50 to 300 ms) added. Trajectories that touch the floor or the arm itself are discarded.
No measurement noise is added.

| Split | Trajectories | Samples | Notes |
|---|---:|---:|---|
| train | 50 | 40,000 | subsets of 1, 5, 15, 50 trajectories = 800, 4,000, 12,000, 40,000 samples |
| val | 8 | 6,400 | model selection |
| test | 15 | 12,000 | same distribution as training |
| test_fast | 15 | 12,000 | the same kind of motion at twice the speed |

3,545 samples of the fast set are faster than every training sample. Out-of-range errors are
reported on these.

## Results

**Analytical model.** The rigid-body part matches MuJoCo to 4e-16 N m. With the smooth friction
model the full model is within 0.018 N m RMSE of `mj_inverse`. The remaining error sits at
velocity reversals, where MuJoCo's friction is a stick-slip constraint. This is the error floor
of every model with a smooth friction term, DeLaN included.

**Prediction.**

| Model | Torque RMSE, test (N m) | Torque RMSE, beyond training speed (N m) | Rollout RMSE at 2 s, test (rad) | Rollout RMSE at 2 s, fast (rad) |
|---|---:|---:|---:|---:|
| Analytical (URDF) | 0.284 | 0.653 | diverges | diverges |
| Analytical (full) | 0.0167 | 0.0198 | 0.044 | 0.061 |
| Black-box MLP | 0.0172 | 0.0392 | 0.184 | 0.625 |
| Black-box MLP (10k) | 0.0157 | 0.0345 | 0.132 | 0.443 |
| DeLaN | 0.0173 | 0.0243 | 0.123 | 0.262 |

- Inside the training range and with all 40,000 samples, the black-box networks are as accurate as
  DeLaN or better for one-step prediction. The 10k MLP is even below the analytical model with the
  true parameters (0.0157 against 0.0167 N m), because a free-form network can fit the
  stick-slip friction that no smooth friction model can represent.
- Beyond the training speed the black-box torque error is 1.6 times DeLaN's, and its 2 s rollout
  error on the fast set is 2.4 times DeLaN's.
- DeLaN needs far less data. With 800 samples its torque RMSE is 0.043 N m against 0.162 N m for
  the parameter-matched MLP (0.167 for the large one). With 4,000 samples DeLaN (0.019) is close to the analytical floor (0.017), while the
  MLP needs all 40,000 samples to get there.

**Energy.** In unforced, undamped motion DeLaN's own energy drifts by 1.06 mJ in 0.5 s, the
same as MuJoCo's integrator (1.07 mJ). The true energy along DeLaN's rollout drifts by 4.2 mJ,
out of a mean initial kinetic energy of 111 mJ. The black-box network has no entry: it has no
energy function and its friction cannot be switched off. With friction, no model gained energy.

**Identified parameters (DeLaN).** M(q) within 1.2 % of MuJoCo, Coulomb friction 0.097 to
0.099 N m (true 0.1), viscous friction 0.002 to 0.004 N m s/rad (true 0), gravity torque RMSE
0.0036 N m.

**Closed loop.** Computed torque at 100 Hz, KP = 49, KD = 14 (natural frequency 7 rad/s).
End-effector RMSE in mm, learned models averaged over 3 seeds:

| Model | Nominal (3.5 s period) | Fast (1.8 s period) | 100 g payload |
|---|---:|---:|---:|
| Analytical (URDF) | 82 | 79 | 155 |
| Analytical (full) | 0.21 | 0.62 | 20.0 |
| Black-box MLP | 1.17 | 2.82 | 19.3 |
| Black-box MLP (10k) | 1.29 | 3.71 | 19.0 |
| DeLaN | 0.70 | 1.12 | 20.3 |

- The URDF model does not track: its torques are too small to move the rotor inertia and overcome
  friction.
- DeLaN tracks better than the parameter-matched black-box network, by a factor of 1.8 at nominal
  speed and 3.3 at the fast speed, where joint 4 reaches 1.6 times the training speed.
- With the payload all models have the same 20 mm error. None of them knows the payload,
  and the error is the uncompensated gravity torque divided by the feedback stiffness.

**More paths, inertia, payload adaptation.** `scripts/08_trajectories.py`, `09_inertia.py` and
`10_payload_adaptation.py` add tracking of a vertical circle, a rounded square and a horizontal
circle, the inertia error without the armature, and fine-tuning on 8 s of payload data. Their
numbers are in `results/trajectories.md`, `results/inertia.json` and `results/payload_adaptation.md`.

**Stick-slip friction.** In the data, MuJoCo's joint friction is a soft constraint: while a
joint sticks the friction torque is exactly linear in its own velocity and acceleration
(R^2 = 1.000), and it saturates at +-0.1 N m when the joint slides. `DeLaNSF`
(`omx/lagrangian.py`) replaces DeLaN's F_c tanh(qd / 0.02) with
f = D qd + smooth_clip(a qd + b qdd, F_c), with a, b, D, F_c >= 0 learned. This adds 8 parameters
and keeps M(q), V(q) and the Euler-Lagrange structure unchanged. Since the torque now depends on
qdd, the forward dynamics is solved by Newton steps with a line search.

## Limits and open points

- The analytical model is generic Euler-Lagrange code that reads the link parameters from the
  MuJoCo model. It is not our hand derivation from Assignment 2; that derivation should be
  checked against it.
- The inverse kinematics in `omx/control.py` is a numerical Newton iteration on MuJoCo's
  Jacobian, not the closed form from Assignment 1.
- The energy test with friction is weak: friction removes about 100 mJ in 0.5 s, so no model
  comes close to gaining energy.
- The data has no measurement noise.
- Tested with Python 3.12, MuJoCo 4.0.1, dm_control 1.0.52, PyTorch 2.15 on CPU.

## External code, models and papers

- OpenMANIPULATOR-X MuJoCo model: ROBOTIS, `robotis_mujoco_menagerie` (commit d8344c0),
  Apache-2.0. https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie
- M. Lutter, C. Ritter, J. Peters, "Deep Lagrangian Networks: Using Physics as Model Prior for
  Deep Learning", ICLR 2019. The DeLaN in `omx/lagrangian.py` is written from the paper; no code
  from the authors' repository is used.
- MuJoCo (Todorov, Erez, Tassa, 2012) and the DeepMind Control Suite (Tassa et al., 2018).
- Code written with the help of Claude (Anthropic).
