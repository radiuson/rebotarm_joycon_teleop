"""Joy-Con IMU -> orientation, for clutch-style wrist control.

`ImuIntegrator` integrates the bias-corrected gyro into O(t), the rotation from the controller's
body frame at time t to its body frame at start. Over a clutch interval [t0, t] the body-frame
relative rotation is O(t0)^T O(t); `world_delta` turns it into a rotation in the robot base frame,
using gravity (accelerometer at t0) for up and the controller face for the user's facing direction:
held upright with the face toward the user, standing behind the robot, the controller's motion is
copied 1:1 onto the gripper (tip the top forward -> gripper tips down, twist -> gripper yaws,
lean left/right -> gripper rolls).

The gyro bias is re-estimated whenever the controller is still (it drifts ~1 deg/s otherwise).
"""
from __future__ import annotations

import numpy as np


def _expm(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / th
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def _orthonormalize(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


class ImuIntegrator:
    def __init__(self, gyro_sign=(1.0, 1.0, 1.0), still_std_dps=3.0, still_s=0.4, bias_alpha=0.05):
        self.gyro_sign = np.asarray(gyro_sign, float)
        self.still_std, self.still_s, self.bias_alpha = still_std_dps, still_s, bias_alpha
        self.reset()

    def reset(self):
        self.O = np.eye(3)
        self.bias = np.zeros(3)
        self.bias_ready = False
        self.acc = np.array([1.0, 0.0, 0.0])
        self._win: list[np.ndarray] = []
        self._win_t = 0.0
        self._n = 0

    def update(self, acc_g, gyro_dps, dt):
        acc = np.asarray(acc_g, float)
        w = np.asarray(gyro_dps, float) * self.gyro_sign
        self.acc = 0.9 * self.acc + 0.1 * acc
        # still = gyro steady (low spread over a short window, whatever its offset) and |acc| ~ 1 g
        if abs(np.linalg.norm(acc) - 1.0) < 0.08 and 0 < dt < 0.1:
            self._win.append(w)
            self._win_t += dt
            if self._win_t >= self.still_s:
                g = np.array(self._win)
                if g.std(0).max() < self.still_std:
                    a = 1.0 if not self.bias_ready else self.bias_alpha
                    self.bias = (1 - a) * self.bias + a * g.mean(0)
                    self.bias_ready = True
                self._win, self._win_t = [], 0.0
        else:
            self._win, self._win_t = [], 0.0
        if 0 < dt < 0.1:
            self.O = self.O @ _expm(np.radians(w - self.bias) * dt)
            self._n += 1
            if self._n % 200 == 0:
                self.O = _orthonormalize(self.O)


def body_to_world(acc_b, face_axis=2, face_sign=1.0):
    """Rotation W (world <- body) at the clutch instant: up from gravity, forward = away from the
    user = minus the face normal (body z for hid_nintendo), projected to horizontal."""
    up = np.asarray(acc_b, float)
    up = up / (np.linalg.norm(up) + 1e-9)
    f = -face_sign * np.eye(3)[face_axis]   # face_sign=-1 if the body axis points into the face
    f = f - (f @ up) * up
    if np.linalg.norm(f) < 0.3:  # controller lying flat: use its top (body x) as forward
        f = np.eye(3)[0] - (np.eye(3)[0] @ up) * up
    f = f / np.linalg.norm(f)
    left = np.cross(up, f)
    return np.vstack([f, left, up])  # rows: world x (forward), y (left), z (up) in body coords


def world_delta(O0, O1, W0, gain=1.0, yaw=True):
    """Rotation of the controller between two integrator states, expressed in the robot base frame."""
    dB = O0.T @ O1
    dW = W0 @ dB @ W0.T
    # axis-angle, scale, optionally drop the yaw (world z) component
    c = np.clip((np.trace(dW) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.eye(3)
    axis = np.array([dW[2, 1] - dW[1, 2], dW[0, 2] - dW[2, 0], dW[1, 0] - dW[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-9:  # ~180 deg, ignore
        return np.eye(3)
    v = axis / n * th * gain
    if not yaw:
        v[2] = 0.0
    return _expm(v)
