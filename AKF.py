
"""
AKF.py
======

Augmented Kalman Filter (AKF) utilities for RC thermal networks.

Primary use-case
----------------
Given:
  - RC network matrices (C, G, B_ext)
  - a single measured node temperature time series y(t) (typically innermost node)
Estimate:
  - the *unknown outer environment temperature* u(t) = T_env(t)

We do this by augmenting the state with u:
  x_{k+1} = A x_k + B u_k + w_x
  u_{k+1} = u_k       + w_u           (random walk)
  y_k     = H x_k     + v_k

This file provides:
  1) Continuous-to-discrete conversion (Van Loan)
  2) Fixed-Q/R Augmented KF for T_env estimation
  3) Simple, robust innovation-based adaptive tuning for Q and/or R
     (covariance matching + NIS-based scaling), suitable for small-sample scenarios.

Notes on "adaptive Q/R"
-----------------------
We implement two lightweight mechanisms commonly used in recent engineering practice:

(A) Measurement noise adaptation (R) via covariance matching
    For scalar measurement y:
      S_pred = H P_pred H^T
      R_est  = nu^2 - S_pred
      R <- (1-γ_R) R + γ_R * clip(R_est, R_min, R_max)

(B) Process noise scaling (λ) via Normalised Innovation Squared (NIS)
    For scalar measurement:
      NIS = nu^2 / (S_pred + R)
    Expected NIS ≈ 1, so we track:
      λ <- (1-γ_Q) λ + γ_Q * clip(NIS/m, λ_min, λ_max)
    Then Q <- λ * Q0

This is not meant to be "state-of-the-art academic" estimation theory,
but it is a practical and stable approach for your application, and is
easy to integrate into learning-based closed loops.

Dependencies
------------
- numpy
- scipy (for expm). If you cannot use scipy, you can replace Van Loan with
  a simpler discretisation (Euler) at the cost of accuracy.

Assumptions
-----------
- RC model: C, G are (N,N), B_ext is (N,) with nonzero entry only at node 0.
- Measurement: one node (inner_idx, default N-1).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

from scipy.linalg import expm


Array = np.ndarray
Number = Union[int, float, np.floating]


# ---------------------------------------------------------------------
# Discretisation: Van Loan (scalar input)
# ---------------------------------------------------------------------

def c2d_vanloan(F: Array, Gu: Array, dt: float) -> Tuple[Array, Array]:
    """
    Continuous -> discrete using Van Loan method for scalar input u.

    Continuous:
        xdot = F x + Gu u   (Gu shape: (n,1))

    Discrete:
        x_{k+1} = A x_k + B u_k

    Returns
    -------
    A : (n,n)
    B : (n,1)
    """
    F = np.asarray(F, dtype=float)
    Gu = np.asarray(Gu, dtype=float)
    dt = float(dt)

    n = F.shape[0]
    if F.shape != (n, n):
        raise ValueError("F must be square (n,n).")
    if Gu.shape not in [(n, 1), (n,)]:
        raise ValueError("Gu must have shape (n,1) or (n,).")
    if Gu.ndim == 1:
        Gu = Gu.reshape(n, 1)

    M = np.block([[F, Gu],
                  [np.zeros((1, n + 1), dtype=float)]])
    Md = expm(M * dt)
    A = Md[:n, :n]
    B = Md[:n, n:n + 1]
    return A, B


# ---------------------------------------------------------------------
# RC model to state-space (continuous)
# ---------------------------------------------------------------------

def rc_continuous_mats(C: Array, G: Array, B_ext: Array) -> Tuple[Array, Array]:
    """
    Build continuous-time state-space matrices (F, Gu) for RC network:

        C dT/dt + G T = B_ext * u(t)

    =>  dT/dt = -C^{-1} G T + C^{-1} B_ext u(t)

    Returns
    -------
    F  : (N,N)
    Gu : (N,1)
    """
    C = np.asarray(C, dtype=float)
    G = np.asarray(G, dtype=float)
    B_ext = np.asarray(B_ext, dtype=float).reshape(-1)

    N = C.shape[0]
    if C.shape != (N, N) or G.shape != (N, N):
        raise ValueError("C and G must be (N,N).")
    if B_ext.shape[0] != N:
        raise ValueError("B_ext must be length N.")

    F = -np.linalg.solve(C, G)
    Gu = np.linalg.solve(C, B_ext.reshape(N, 1))
    return F, Gu


# ---------------------------------------------------------------------
# Augmented system construction
# ---------------------------------------------------------------------

def build_augmented_system(A: Array, B: Array, Hx: Array) -> Tuple[Array, Array]:
    """
    Given discrete x_{k+1}=A x_k + B u_k, y_k=Hx x_k,
    augment with u_{k+1}=u_k (random walk in process noise):

        [x_{k+1}]   [A  B] [x_k] + w
        [u_{k+1}] = [0  1] [u_k]

        y_k = [Hx 0] [x_k; u_k] + v_k

    Returns
    -------
    Aa : (N+1, N+1)
    Ha : (m,   N+1)
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    Hx = np.asarray(Hx, float)

    N = A.shape[0]
    if A.shape != (N, N):
        raise ValueError("A must be (N,N).")
    if B.shape not in [(N, 1), (N,)]:
        raise ValueError("B must be (N,1) or (N,).")
    if B.ndim == 1:
        B = B.reshape(N, 1)

    m = Hx.shape[0]
    if Hx.shape[1] != N:
        raise ValueError("Hx must be (m,N).")

    Aa = np.block([[A, B],
                   [np.zeros((1, N), dtype=float), np.ones((1, 1), dtype=float)]])
    Ha = np.hstack([Hx, np.zeros((m, 1), dtype=float)])
    return Aa, Ha


# ---------------------------------------------------------------------
# Adaptive configuration
# ---------------------------------------------------------------------

@dataclass
class AdaptiveQRConfig:
    """
    Simple adaptive Q/R configuration.

    enable_R:
      - adapt measurement noise variance/covariance using covariance matching.

    enable_lambda:
      - adapt a scalar scale λ applied to base process covariance Q0.

    gamma_R, gamma_lambda:
      - forgetting factors (0<gamma<=1). Smaller = smoother (more stable).

    bounds:
      - R_min/R_max for scalar measurement
      - lambda_min/lambda_max for Q scaling
    """
    enable_R: bool = True
    enable_lambda: bool = True

    gamma_R: float = 0.01
    gamma_lambda: float = 0.01

    R_min: float = 1e-8
    R_max: float = 1e6

    lambda_min: float = 0.1
    lambda_max: float = 100.0


# ---------------------------------------------------------------------
# Core Augmented KF
# ---------------------------------------------------------------------

class AugmentedKF:
    """
    Augmented Kalman Filter for state x and unknown input u (random walk).

    Supports:
      - fixed Q/R
      - innovation-based adaptation of R and/or process noise scaling λ

    Uses Joseph form covariance update for stability.
    """

    def __init__(
        self,
        Aa: Array,
        Ha: Array,
        Q0: Array,
        R0: Array,
        x0: Array,
        P0: Array,
        *,
        adaptive: Optional[AdaptiveQRConfig] = None,
    ):
        self.Aa = np.asarray(Aa, float)
        self.Ha = np.asarray(Ha, float)
        self.Q0 = np.asarray(Q0, float)
        self.R = np.asarray(R0, float)

        self.x = np.asarray(x0, float).reshape(-1, 1)
        self.P = np.asarray(P0, float)

        n = self.Aa.shape[0]
        m = self.Ha.shape[0]

        if self.Aa.shape != (n, n):
            raise ValueError("Aa must be square.")
        if self.Ha.shape[1] != n:
            raise ValueError("Ha must have shape (m,n).")
        if self.Q0.shape != (n, n):
            raise ValueError("Q0 must be (n,n).")
        if self.R.shape != (m, m):
            raise ValueError("R0 must be (m,m).")
        if self.P.shape != (n, n):
            raise ValueError("P0 must be (n,n).")
        if self.x.shape[0] != n:
            raise ValueError("x0 must be length n.")

        self.I = np.eye(n, dtype=float)
        self.adaptive = adaptive
        self.lambda_scale = 1.0

    def _make_Q(self) -> Array:
        if self.adaptive is not None and self.adaptive.enable_lambda:
            return self.Q0 * float(self.lambda_scale)
        return self.Q0

    def predict(self) -> Tuple[Array, Array]:
        Q = self._make_Q()
        x_pred = self.Aa @ self.x
        P_pred = self.Aa @ self.P @ self.Aa.T + Q
        return x_pred, P_pred

    def update(self, y: Array, x_pred: Array, P_pred: Array) -> Dict[str, Array]:
        y = np.asarray(y, float).reshape(-1, 1)
        m = self.Ha.shape[0]
        if y.shape[0] != m:
            raise ValueError("y dimension mismatch.")

        nu = y - (self.Ha @ x_pred)                     # innovation
        S = self.Ha @ P_pred @ self.Ha.T + self.R       # innovation covariance

        K = P_pred @ self.Ha.T @ np.linalg.inv(S)       # Kalman gain

        x_upd = x_pred + K @ nu

        # Joseph form
        KH = K @ self.Ha
        P_upd = (self.I - KH) @ P_pred @ (self.I - KH).T + K @ self.R @ K.T

        self.x = x_upd
        self.P = P_upd

        return {"nu": nu, "S": S, "K": K}

    def adapt(self, nu: Array, S: Array, P_pred: Array) -> None:
        if self.adaptive is None:
            return

        cfg = self.adaptive
        m = self.Ha.shape[0]

        # NIS
        nis = float((nu.T @ np.linalg.inv(S) @ nu).squeeze())

        # adapt λ (process noise scale)
        if cfg.enable_lambda and np.isfinite(nis):
            target = nis / float(m)  # expected ~1
            lam = (1.0 - cfg.gamma_lambda) * float(self.lambda_scale) + cfg.gamma_lambda * target
            lam = max(cfg.lambda_min, min(lam, cfg.lambda_max))
            self.lambda_scale = lam

        # adapt R (covariance matching)
        if cfg.enable_R:
            HPHT = self.Ha @ P_pred @ self.Ha.T
            R_est = (nu @ nu.T) - HPHT
            R_est = 0.5 * (R_est + R_est.T)

            if m == 1:
                r = float(R_est.squeeze())
                r = max(cfg.R_min, min(r, cfg.R_max))
                r_new = (1.0 - cfg.gamma_R) * float(self.R.squeeze()) + cfg.gamma_R * r
                r_new = max(cfg.R_min, min(r_new, cfg.R_max))
                self.R = np.array([[r_new]], dtype=float)
            else:
                w, V = np.linalg.eigh(R_est)
                w = np.clip(w, cfg.R_min, cfg.R_max)
                R_psd = V @ np.diag(w) @ V.T
                self.R = (1.0 - cfg.gamma_R) * self.R + cfg.gamma_R * R_psd

    def step(self, y: Array) -> Dict[str, Array]:
        x_pred, P_pred = self.predict()
        info = self.update(y, x_pred, P_pred)
        self.adapt(info["nu"], info["S"], P_pred)
        return info


# ---------------------------------------------------------------------
# High-level wrappers for T_env estimation
# ---------------------------------------------------------------------

def estimate_env_from_inner_trace_akf(
    y_inner: Array,
    C: Array,
    G: Array,
    B_ext: Array,
    dt: float,
    *,
    inner_idx: Optional[int] = None,
    Qx_scale: float = 1e-6,
    qu: float = 5e-4,
    R: float = 1e-3,
    x0: Optional[Array] = None,
    u0: float = 25.0,
    Px0_scale: float = 1e3,
    Pu0: float = 1e2,
) -> Tuple[Array, Array]:
    """
    Fixed-Q/R Augmented KF: estimate environment temperature u(t) from one node measurement.
    """
    y_inner = np.asarray(y_inner, float).reshape(-1)
    N = C.shape[0]
    if inner_idx is None:
        inner_idx = N - 1

    F, Gu = rc_continuous_mats(C, G, B_ext)
    A, B = c2d_vanloan(F, Gu, dt)

    Hx = np.zeros((1, N), dtype=float)
    Hx[0, inner_idx] = 1.0
    Aa, Ha = build_augmented_system(A, B, Hx)

    Qx = np.eye(N, dtype=float) * float(Qx_scale)
    Q0 = np.block([[Qx, np.zeros((N, 1), dtype=float)],
                   [np.zeros((1, N), dtype=float), np.array([[float(qu)]], dtype=float)]])
    R0 = np.array([[float(R)]], dtype=float)

    if x0 is None:
        x0 = np.zeros((N, 1), dtype=float)
    else:
        x0 = np.asarray(x0, float).reshape(N, 1)

    xa0 = np.vstack([x0, np.array([[float(u0)]], dtype=float)])
    P0 = np.block([[np.eye(N, dtype=float) * float(Px0_scale), np.zeros((N, 1), dtype=float)],
                   [np.zeros((1, N), dtype=float), np.array([[float(Pu0)]], dtype=float)]])

    kf = AugmentedKF(Aa, Ha, Q0, R0, xa0, P0, adaptive=None)

    T = len(y_inner)
    u_hat = np.zeros(T, dtype=float)
    x_hat = np.zeros((T, N), dtype=float)

    for k in range(T):
        kf.step(np.array([[y_inner[k]]], dtype=float))
        xa = kf.x
        x_hat[k, :] = xa[:-1, 0]
        u_hat[k] = xa[-1, 0]

    return u_hat, x_hat


def estimate_env_from_inner_trace_adaptive_akf(
    y_inner: Array,
    C: Array,
    G: Array,
    B_ext: Array,
    dt: float,
    *,
    inner_idx: Optional[int] = None,
    Qx_scale0: float = 1e-6,
    qu0: float = 1e-3,
    R0: float = 1e-3,
    x0: Optional[Array] = None,
    u0: float = 25.0,
    Px0_scale: float = 1e2,
    Pu0: float = 1e2,
    adaptive_cfg: Optional[AdaptiveQRConfig] = None,
) -> Tuple[Array, Array, Dict[str, Array]]:
    """
    Adaptive Augmented KF: self-tuning Q (via λ) and/or R (cov-matching).
    Returns diagnostics for debugging and for feeding features into NN.
    """
    y_inner = np.asarray(y_inner, float).reshape(-1)
    N = C.shape[0]
    if inner_idx is None:
        inner_idx = N - 1

    F, Gu = rc_continuous_mats(C, G, B_ext)
    A, B = c2d_vanloan(F, Gu, dt)

    Hx = np.zeros((1, N), dtype=float)
    Hx[0, inner_idx] = 1.0
    Aa, Ha = build_augmented_system(A, B, Hx)

    Qx0 = np.eye(N, dtype=float) * float(Qx_scale0)
    Q0 = np.block([[Qx0, np.zeros((N, 1), dtype=float)],
                   [np.zeros((1, N), dtype=float), np.array([[float(qu0)]], dtype=float)]])
    R0m = np.array([[float(R0)]], dtype=float)

    if x0 is None:
        x0 = np.zeros((N, 1), dtype=float)
    else:
        x0 = np.asarray(x0, float).reshape(N, 1)
    xa0 = np.vstack([x0, np.array([[float(u0)]], dtype=float)])

    P0 = np.block([[np.eye(N, dtype=float) * float(Px0_scale), np.zeros((N, 1), dtype=float)],
                   [np.zeros((1, N), dtype=float), np.array([[float(Pu0)]], dtype=float)]])

    if adaptive_cfg is None:
        adaptive_cfg = AdaptiveQRConfig(
            enable_R=True,
            enable_lambda=True,
            gamma_R=0.01,
            gamma_lambda=0.01,
            R_min=1e-8,
            R_max=1e6,
            lambda_min=0.1,
            lambda_max=100.0,
        )

    kf = AugmentedKF(Aa, Ha, Q0, R0m, xa0, P0, adaptive=adaptive_cfg)

    T = len(y_inner)
    u_hat = np.zeros(T, dtype=float)
    x_hat = np.zeros((T, N), dtype=float)

    R_hist = np.zeros(T, dtype=float)
    lam_hist = np.zeros(T, dtype=float)
    nis_hist = np.zeros(T, dtype=float)

    for k in range(T):
        x_pred, P_pred = kf.predict()
        yk = np.array([[y_inner[k]]], dtype=float)

        nu = yk - (Ha @ x_pred)
        S = Ha @ P_pred @ Ha.T + kf.R
        nis = float((nu.T @ np.linalg.inv(S) @ nu).squeeze())

        info = kf.update(yk, x_pred, P_pred)
        kf.adapt(info["nu"], info["S"], P_pred)

        xa = kf.x
        x_hat[k, :] = xa[:-1, 0]
        u_hat[k] = xa[-1, 0]

        R_hist[k] = float(kf.R.squeeze())
        lam_hist[k] = float(kf.lambda_scale)
        nis_hist[k] = nis

    diag = {"R_hist": R_hist, "lambda_hist": lam_hist, "nis_hist": nis_hist}
    return u_hat, x_hat, diag


# ---------------------------------------------------------------------
# Backward compatible wrappers for your earlier function names
# ---------------------------------------------------------------------

def adaptive_kf(
    y_inner: Array,
    C: Array,
    G: Array,
    B_ext: Array,
    dt: float,
    *,
    inner_idx: Optional[int] = None,
    Qx_scale0: float = 1e-6,
    qu0: float = 1e-3,
    R0: float = 1e-3,
    Px0_scale: float = 1e2,
    Pu0: float = 1e2,
    gamma_Q: float = 0.005,
    gamma_R: float = 0.005,
    R_min: float = 1e-6,
    lambda_min: float = 0.1,
    lambda_max: float = 10.0,
):
    cfg = AdaptiveQRConfig(
        enable_R=True,
        enable_lambda=True,
        gamma_R=float(gamma_R),
        gamma_lambda=float(gamma_Q),
        R_min=float(R_min),
        R_max=1e6,
        lambda_min=float(lambda_min),
        lambda_max=float(lambda_max),
    )
    u_hat, x_hat, diag = estimate_env_from_inner_trace_adaptive_akf(
        y_inner=y_inner, C=C, G=G, B_ext=B_ext, dt=dt,
        inner_idx=inner_idx,
        Qx_scale0=Qx_scale0, qu0=qu0, R0=R0,
        Px0_scale=Px0_scale, Pu0=Pu0,
        adaptive_cfg=cfg
    )
    return u_hat, x_hat, float(diag["R_hist"][-1]), float(diag["lambda_hist"][-1])


def adaptive_kf_fast(
    y: Array,
    C: Array,
    G: Array,
    B_ext: Array,
    dt: float,
    *,
    inner_idx: Optional[int] = None,
    Qx_scale0: float = 1e-4,
    qu0: float = 1e-2,
    R: float = 0.1,
    Px0_scale: float = 1e3,
    Pu0: float = 1e2,
    gamma_lambda: float = 0.1,
    lambda_min: float = 10.0,
    lambda_max: float = 200.0,
) -> Array:
    cfg = AdaptiveQRConfig(
        enable_R=False,
        enable_lambda=True,
        gamma_lambda=float(gamma_lambda),
        lambda_min=float(lambda_min),
        lambda_max=float(lambda_max),
    )
    u_hat, _, _ = estimate_env_from_inner_trace_adaptive_akf(
        y_inner=y, C=C, G=G, B_ext=B_ext, dt=dt,
        inner_idx=inner_idx,
        Qx_scale0=Qx_scale0, qu0=qu0, R0=R,
        Px0_scale=Px0_scale, Pu0=Pu0,
        adaptive_cfg=cfg
    )
    return u_hat
