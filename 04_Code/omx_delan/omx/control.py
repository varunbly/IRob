"""End-effector references (figure-8, circle, rounded square, horizontal circle; via inverse
kinematics) and the computed-torque controller."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from .sim import CTRL_DT, Arm

KP, KD = 49.0, 14.0     # 1/s^2, 1/s: error dynamics with natural frequency 7 rad/s, critically damped
CENTRE = np.array([0.20, 0.0, 0.15])   # m, centre of the figure-8 in front of the arm
AMP_Y, AMP_Z = 0.10, 0.05              # m
PITCH = 0.0                            # rad, gripper kept horizontal (q2 + q3 + q4)


def figure8(s):
    """End-effector position on the figure-8 for phase s in [0, 2 pi)."""
    s = np.asarray(s, dtype=float)
    return np.stack([np.full_like(s, CENTRE[0]), CENTRE[1] + AMP_Y * np.sin(s),
                     CENTRE[2] + AMP_Z * np.sin(2 * s)], axis=-1)


def circle(s, r=0.06):
    """Vertical circle in the y-z plane, radius 6 cm."""
    s = np.asarray(s, dtype=float)
    return np.stack([np.full_like(s, CENTRE[0]), CENTRE[1] + r * np.sin(s),
                     CENTRE[2] + r * np.cos(s)], axis=-1)


def rounded_square(s, a=0.08, b=0.05):
    """Rounded square (superellipse |y/a|^4 + |z/b|^4 = 1) in the y-z plane, 16 cm x 10 cm.
    Smooth everywhere, but with sharp turns at the corners (large accelerations)."""
    s = np.asarray(s, dtype=float)
    c, sn = np.cos(s), np.sin(s)
    k = (c ** 4 + sn ** 4) ** -0.25
    return np.stack([np.full_like(s, CENTRE[0]), CENTRE[1] + a * c * k,
                     CENTRE[2] + b * sn * k], axis=-1)


def horizontal_circle(s, r=0.05, centre=(0.24, 0.0, 0.14)):
    """Horizontal circle in the x-y plane: the reach changes, so joints 2-4 and the base
    joint all move strongly (unlike the vertical shapes)."""
    s = np.asarray(s, dtype=float)
    return np.stack([centre[0] + r * np.cos(s), centre[1] + r * np.sin(s),
                     np.full_like(s, centre[2])], axis=-1)


SHAPES = {"figure8": figure8, "circle": circle, "square": rounded_square,
          "horizontal_circle": horizontal_circle}
SHAPE_LABEL = {"figure8": "Figure-8", "circle": "Vertical circle", "square": "Rounded square",
               "horizontal_circle": "Horizontal circle"}
SHAPE_PLANE = {"figure8": (1, 2), "circle": (1, 2), "square": (1, 2), "horizontal_circle": (0, 1)}


def inverse_kinematics(arm: Arm, p_des, q_init, pitch=PITCH, iters=100, tol=1e-10):
    """Damped Newton iteration on [end-effector position; gripper pitch] (4 equations,
    4 joints) with MuJoCo's site Jacobian. Replace with the Assignment-1 closed form
    if you prefer; the reference is the same."""
    q = np.array(q_init, dtype=float)
    for _ in range(iters):
        o = arm.query(q)
        jp = np.zeros((3, arm.n))
        mujoco.mj_jacSite(arm.m, arm._scratch(), jp, None, arm.ee_id)
        r = np.concatenate([o["ee"] - p_des, [q[1] + q[2] + q[3] - pitch]])
        if np.abs(r).max() < tol:
            break
        J = np.vstack([jp, [0.0, 1.0, 1.0, 1.0]])
        q -= np.linalg.solve(J.T @ J + 1e-10 * np.eye(4), J.T @ r)
    assert np.abs(r).max() < 1e-6, "inverse kinematics did not converge"
    return q


RAMP = 1.0   # s, the reference starts at rest and reaches full speed after RAMP


@dataclass
class Reference:
    period: float
    spline: CubicSpline      # joint angles as a periodic function of the phase s
    path: callable = figure8 # end-effector path as a function of the phase s

    def phase(self, t):
        """Phase s(t) and its first two time derivatives. Constant acceleration for
        the first RAMP seconds (start at rest), constant speed 2 pi / period after."""
        t = np.asarray(t, dtype=float)
        w = 2 * np.pi / self.period
        ramp = t < RAMP
        s = np.where(ramp, 0.5 * w * t * t / RAMP, w * (t - 0.5 * RAMP))
        sd = np.where(ramp, w * t / RAMP, w)
        sdd = np.where(ramp, w / RAMP, 0.0)
        return s, sd, sdd

    def __call__(self, t):
        s, sd, sdd = self.phase(t)
        sm = s % (2 * np.pi)
        q1, q2 = self.spline(sm, 1), self.spline(sm, 2)
        return (self.spline(sm), q1 * sd[..., None],
                q2 * (sd ** 2)[..., None] + q1 * sdd[..., None])

    def ee(self, t):
        return self.path(self.phase(t)[0])

    def duration(self, n_periods):
        """Time needed to run through n_periods of phase."""
        return n_periods * self.period + 0.5 * RAMP

    def settled(self, t):
        """True after the first full period (errors are evaluated from there)."""
        return self.phase(t)[0] >= 2 * np.pi


def _first_ik(arm: Arm, p):
    """IK for the first point of a path, trying a few elbow-up initial guesses."""
    for guess in ([0.0, -0.6, 0.6, 0.0], [0.0, -0.3, 0.3, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]):
        guess = np.array(guess)
        guess[0] = np.arctan2(p[1], p[0])
        try:
            return inverse_kinematics(arm, p, guess, iters=300)
        except AssertionError:
            continue
    raise AssertionError("inverse kinematics did not converge for the first point of the path")


def make_reference(arm: Arm, period: float, n_knots: int = 400, shape: str = "figure8") -> Reference:
    """Joint-space reference for one of the end-effector paths in SHAPES."""
    path = SHAPES[shape]
    s = np.linspace(0, 2 * np.pi, n_knots + 1)
    pts = path(s[:-1])
    q_prev = _first_ik(arm, pts[0])
    q = []
    for p in pts:
        q_prev = inverse_kinematics(arm, p, q_prev)
        q.append(q_prev)
    q.append(q[0])
    return Reference(period, CubicSpline(s, np.array(q), bc_type="periodic"), path)


def track(arm: Arm, model, ref: Reference, n_periods: int = 4, kp: float = KP, kd: float = KD):
    """Computed-torque control  tau = model.inverse(q, qd, qdd_d + kd ed + kp e)
    at 100 Hz. `model` is any object with inverse(q, qd, qdd)."""
    n_steps = int(round(ref.duration(n_periods) / CTRL_DT))
    t = np.arange(n_steps) * CTRL_DT
    q_d, qd_d, qdd_d = ref(t)
    arm.reset(q_d[0], qd_d[0])
    log = {k: [] for k in ("q", "qd", "tau", "ee")}
    as_t = lambda x: torch.as_tensor(x, dtype=torch.get_default_dtype()).unsqueeze(0)
    contact = False
    for k in range(n_steps):
        q, qd = arm.q, arm.qd
        v = qdd_d[k] + kd * (qd_d[k] - qd) + kp * (q_d[k] - q)
        tau = model.inverse(as_t(q), as_t(qd), as_t(v)).detach().numpy()[0]
        tau = arm.apply(tau)
        contact |= arm.in_contact()
        log["q"].append(q), log["qd"].append(qd), log["tau"].append(tau), log["ee"].append(arm.ee_pos())
        arm.step()
    out = {k: np.array(v) for k, v in log.items()}
    out.update(t=t, q_d=q_d, ee_d=ref.ee(t), contact=contact)
    return out


def metrics(run: dict, ref: Reference):
    """Errors after the first period."""
    m = ref.settled(run["t"])
    e_q = run["q"][m] - run["q_d"][m]
    e_ee = np.linalg.norm(run["ee"][m] - run["ee_d"][m], axis=-1)
    return dict(joint_rmse_rad=float(np.sqrt((e_q ** 2).mean())),
                ee_rmse_mm=float(1e3 * np.sqrt((e_ee ** 2).mean())),
                ee_max_mm=float(1e3 * e_ee.max()),
                torque_rms=float(np.sqrt((run["tau"][m] ** 2).mean())),
                torque_step_rms=float(np.sqrt((np.diff(run["tau"][m], axis=0) ** 2).mean())),
                saturated_fraction=float((np.abs(run["tau"][m]) >= 4.1 - 1e-9).any(-1).mean()),
                contact=bool(run["contact"]))
