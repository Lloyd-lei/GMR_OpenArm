"""
Damped-least-squares Jacobian IK solver with joint regularization.

This module is pure IK math — it operates on a MuJoCo model/data pair
and knows nothing about SMPL or coordinate conventions.
"""

import numpy as np
import mujoco

from . import config as cfg


class JacobianIKSolver:
    """
    Weighted damped-least-squares IK with soft joint regularization.

    The solver stacks position-tracking objectives and joint regularization
    into a single least-squares system, then solves with Tikhonov damping.

    Parameters
    ----------
    model : mujoco.MjModel
    data : mujoco.MjData
    regularization : list of (qpos_index, neutral_value, weight)
        Soft constraints pulling specific joints toward neutral.
    alpha : float
        Step size per iteration.
    damping : float
        Damped least-squares regularization coefficient.
    max_dq : float
        Per-iteration joint velocity clamp (radians).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        regularization: list | None = None,
        alpha: float = cfg.IK_STEP_SIZE,
        damping: float = cfg.IK_DAMPING,
        max_dq: float = cfg.IK_MAX_DQ,
    ):
        self.model = model
        self.data = data
        self.nv = model.nv
        self.nq = model.nq

        self.qmin = model.jnt_range[:, 0].copy()
        self.qmax = model.jnt_range[:, 1].copy()

        self.regularization = regularization or []
        self.alpha = alpha
        self.damping = damping
        self.max_dq = max_dq

    def step(self, targets: list[tuple[int, np.ndarray, float]]) -> float:
        """
        One IK iteration.

        Parameters
        ----------
        targets : list of (body_id, target_pos, weight)
            Position-tracking targets in MuJoCo world frame.

        Returns
        -------
        float : weighted squared position error (excludes regularization).
        """
        mujoco.mj_forward(self.model, self.data)

        n_pos = len(targets)
        n_reg = len(self.regularization)
        total_rows = 3 * n_pos + n_reg

        J = np.zeros((total_rows, self.nv))
        e = np.zeros(total_rows)

        for i, (body_id, target_pos, w) in enumerate(targets):
            err = target_pos - self.data.xpos[body_id]
            jacp = np.zeros((3, self.nv))
            mujoco.mj_jacBody(self.model, self.data, jacp, None, body_id)
            r = slice(3 * i, 3 * i + 3)
            J[r] = w * jacp
            e[r] = w * err

        pos_rows = 3 * n_pos
        for j, (qi, neutral, w_reg) in enumerate(self.regularization):
            row = pos_rows + j
            J[row, qi] = w_reg
            e[row] = w_reg * (neutral - self.data.qpos[qi])

        JJt = J @ J.T + self.damping * np.eye(total_rows)
        dq = J.T @ np.linalg.solve(JJt, e)

        if (peak := np.max(np.abs(dq))) > self.max_dq:
            dq *= self.max_dq / peak

        self.data.qpos[:] += self.alpha * dq
        self.data.qpos[:] = np.clip(self.data.qpos, self.qmin, self.qmax)

        return float(np.sum(e[:pos_rows] ** 2))

    def solve(
        self,
        targets: list[tuple[int, np.ndarray, float]],
        max_iter: int = cfg.IK_MAX_ITER,
        tol: float = cfg.IK_CONVERGENCE,
    ) -> tuple[np.ndarray, float]:
        """
        Run IK to convergence from the current qpos.

        Returns
        -------
        (qpos_copy, final_error)
        """
        err = np.inf
        for _ in range(max_iter):
            err = self.step(targets)
            if err < tol:
                break
        return self.data.qpos.copy(), err

    def solve_multistart(
        self,
        targets: list[tuple[int, np.ndarray, float]],
        seeds: list[np.ndarray],
        max_iter: int = cfg.IK_MAX_ITER_MULTISTART,
        tol: float = cfg.IK_CONVERGENCE,
    ) -> tuple[np.ndarray, float]:
        """
        Try IK from multiple seed configurations, return the best.

        Parameters
        ----------
        seeds : list of qpos arrays
            Starting configurations (current qpos is always prepended).
        """
        prev = self.data.qpos.copy()
        candidates = [prev] + seeds

        best_qpos = None
        best_err = np.inf

        for seed in candidates:
            self.data.qpos[:] = seed.copy()
            qpos, err = self.solve(targets, max_iter=max_iter, tol=tol)
            if err < best_err:
                best_err = err
                best_qpos = qpos

        self.data.qpos[:] = best_qpos
        return best_qpos, best_err
