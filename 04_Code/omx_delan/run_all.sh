#!/usr/bin/env bash
# Reproduces every dataset, weight file, number and figure. About 1 hour on 2 CPU cores.
set -e
export MUJOCO_GL=${MUJOCO_GL:-egl}
python scripts/02_generate_data.py
python scripts/01_sanity_checks.py
python scripts/03_train.py
python scripts/04_open_loop.py
python scripts/05_closed_loop.py
python scripts/06_render_demo.py
python scripts/07_summary.py
python scripts/08_trajectories.py
python scripts/09_inertia.py
python scripts/10_payload_adaptation.py
python scripts/11_stick_slip_friction.py
python scripts/12_gain_sweep.py
