
"""
RCModel.py
==========

A lightweight, reusable RC (thermal resistance-capacitance) network model builder and simulator
for layered cylindrical thermocouple/sheath structures.

Key features
------------
- Supports 1/2/3/... layers via `layer_bounds` (outer -> inner radii).
- User-defined node count (N) via face radii generation utilities (log/linear/power).
- Finite-volume style impedance (recommended) or lumped node-to-node impedance.
- Implicit Euler forward simulation for temperature field.
- Efficient update when outer convection coefficient h_ext changes:
    only TWO elements change:
        G[0,0]  and  B_ext[0]
  (Similarly for inner convection h_in: only G[-1,-1] and B_in[-1] change.)

Conventions
-----------
- Radii are strictly decreasing (outer -> inner).
- Node indexing: 0 is the outermost node, N-1 is the innermost node.
- Boundary inputs:
    - Outer environment temperature: T_env(t) applied at outer surface.
    - Inner "core" temperature: T_core(t) applied at inner surface (optional).
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as la
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

Number = Union[int, float, np.floating]


# -------------------------- helpers: geometry & heat transfer --------------------------

SIGMA = 5.670374419e-8  # Stefan–Boltzmann constant

def series(*Rs: Number) -> float:
    return float(np.sum(Rs))

def parallel(*Rs: Number) -> float:
    """Parallel thermal resistance, ignores non-finite / non-positive values."""
    inv = 0.0
    for R in Rs:
        R = float(R)
        if np.isfinite(R) and R > 0.0:
            inv += 1.0 / R
    return np.inf if inv == 0.0 else 1.0 / inv

def R_seg(a: Number, b: Number, k: Number, L: Number = 1.0) -> float:
    """
    Cylindrical conduction resistance between radii a and b:
        R = ln(r_hi/r_lo) / (2*pi*k*L)
    Automatically orders radii so the resistance is positive.
    """
    a = float(a); b = float(b); k = float(k); L = float(L)
    r_hi = max(a, b); r_lo = min(a, b)
    if r_lo <= 0 or r_hi <= 0 or r_hi == r_lo:
        return 0.0
    return float(np.log(r_hi / r_lo) / (2.0 * np.pi * k * L))

def R_conv_cyl(h: Number, r: Number, L: Number) -> float:
    h = float(h); r = float(r); L = float(L)
    if h <= 0.0:
        return np.inf
    A = 2.0 * np.pi * r * L
    return float(1.0 / (h * A))

def R_rad_cyl(eps: Number, T_ref: Number, r: Number, L: Number) -> float:
    eps = float(eps); T_ref = float(T_ref); r = float(r); L = float(L)
    if eps <= 0.0:
        return np.inf
    # Linearized radiation coefficient around T_ref
    h_rad = 4.0 * eps * SIGMA * (T_ref ** 3)
    A = 2.0 * np.pi * r * L
    return float(1.0 / (h_rad * A))

def _validate_decreasing(arr: Sequence[Number], name: str) -> None:
    a = np.asarray(arr, float)
    if not np.all(a[:-1] > a[1:]):
        raise ValueError(f"{name} must be strictly decreasing (outer -> inner).")

def _find_layer_index(r_node: float, layer_bounds: np.ndarray) -> int:
    """
    Determine which layer a node radius belongs to.
    layer_bounds length M+1, decreasing: [r1, r2, ..., r_{M+1}]
    Returns layer index in [0, M-1].
    """
    M = len(layer_bounds) - 1
    for i in range(M):
        if r_node >= layer_bounds[i+1]:
            return i
    return M - 1


# -------------------------- face radii generators --------------------------

def generate_face_radii_linear(layer_bounds: Sequence[Number], n_nodes: int) -> np.ndarray:
    """
    Linear spacing over [outer, inner] then "snap" layer interfaces into the grid.
    Returns face radii of length n_nodes+1 (outer -> inner).
    """
    layer_bounds = np.asarray(layer_bounds, float)
    _validate_decreasing(layer_bounds, "layer_bounds")
    r_out, r_in = layer_bounds[0], layer_bounds[-1]
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    faces = np.linspace(r_out, r_in, n_nodes + 1)

    # snap interfaces into closest face
    for b in layer_bounds:
        idx = int(np.argmin(np.abs(faces - b)))
        faces[idx] = b
    faces = np.sort(faces)[::-1]
    # ensure strict decreasing (tiny perturb if needed)
    for i in range(len(faces) - 1):
        if faces[i] <= faces[i+1]:
            faces[i+1] = faces[i] - 1e-12
    return faces

def generate_face_radii_log(layer_bounds: Sequence[Number], n_nodes: int) -> np.ndarray:
    """
    Log-like spacing (geomspace) over [outer, inner], then rescale thicknesses so
    total thickness matches, then snap interfaces.
    Returns face radii of length n_nodes+1 (outer -> inner).
    """
    layer_bounds = np.asarray(layer_bounds, float)
    _validate_decreasing(layer_bounds, "layer_bounds")
    r_out, r_in = layer_bounds[0], layer_bounds[-1]
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")

    r0 = np.geomspace(r_out, r_in, num=n_nodes + 1)
    d0 = r0[:-1] - r0[1:]       # >0
    d = d0[::-1]
    total = r_out - r_in
    d *= total / d.sum()
    faces = np.empty_like(r0)
    faces[0] = r_out
    faces[1:] = r_out - np.cumsum(d)

    # snap interfaces
    for b in layer_bounds:
        idx = int(np.argmin(np.abs(faces - b)))
        faces[idx] = b
    faces = np.sort(faces)[::-1]
    # enforce strict decreasing
    for i in range(len(faces) - 1):
        if faces[i] <= faces[i+1]:
            faces[i+1] = faces[i] - 1e-12
    return faces

def generate_face_radii_power(layer_bounds: Sequence[Number], n_nodes: int, p: float = 2.0, side: str = "outer") -> np.ndarray:
    """
    Power-law clustering spacing over [outer, inner].
    side='outer' densifies near outer surface, side='inner' densifies near inner surface.
    Returns face radii of length n_nodes+1 (outer -> inner).
    """
    layer_bounds = np.asarray(layer_bounds, float)
    _validate_decreasing(layer_bounds, "layer_bounds")
    r_out, r_in = layer_bounds[0], layer_bounds[-1]
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    if p <= 0:
        raise ValueError("p must be > 0")

    s = np.linspace(0.0, 1.0, n_nodes + 1)
    if side == "outer":
        tau = s ** p
    elif side == "inner":
        tau = 1.0 - (1.0 - s) ** p
    else:
        raise ValueError("side must be 'outer' or 'inner'")

    faces = r_out - (r_out - r_in) * tau
    # snap interfaces
    for b in layer_bounds:
        idx = int(np.argmin(np.abs(faces - b)))
        faces[idx] = b
    faces = np.sort(faces)[::-1]
    for i in range(len(faces) - 1):
        if faces[i] <= faces[i+1]:
            faces[i+1] = faces[i] - 1e-12
    return faces


# -------------------------- core builder: from faces --------------------------

@dataclass
class RCInfo:
    node_radii: np.ndarray            # (N,)
    face_radii: np.ndarray            # (N+1,)
    layer_bounds: np.ndarray          # (M+1,)
    node_layers: np.ndarray           # (N,) layer index per node
    N_nodes: int
    N_layers: int
    use_fvm_impedance: bool


def build_RC_layered_from_faces(
    face_radii: Sequence[Number],
    layer_bounds: Sequence[Number],
    k_list: Sequence[Number],
    rho_list: Sequence[Number],
    c_list: Sequence[Number],
    *,
    h_ext: float = 5000.0,
    eps_rad: float = 0.0,
    T_ref_rad: float = 300.0,
    h_in: float = 0.0,
    L: float = 1.0,
    Rc_interfaces: Optional[Sequence[Number]] = None,
    outer_bc: str = "series",
    dr_outer_fdm: Optional[float] = None,
    inner_bc: str = "series",
    dr_inner_fdm: Optional[float] = None,
    use_fvm_impedance: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RCInfo, Dict[str, float]]:
    """
    Build RC network matrices from pre-defined control-volume face radii.

    Returns
    -------
    C : (N,N) diagonal heat capacity matrix
    G : (N,N) conductance matrix (includes boundary shunt terms)
    B_ext : (N,) outer boundary injection vector
    B_in  : (N,) inner boundary injection vector
    info  : RCInfo
    boundary_cache : dict storing boundary conductances for fast updates
    """
    face_radii = np.asarray(face_radii, float)
    layer_bounds = np.asarray(layer_bounds, float)
    _validate_decreasing(face_radii, "face_radii")
    _validate_decreasing(layer_bounds, "layer_bounds")
    if face_radii[0] > layer_bounds[0] or face_radii[-1] < layer_bounds[-1]:
        raise ValueError("face_radii range must lie within layer_bounds range.")

    N = len(face_radii) - 1
    if N < 1:
        raise ValueError("Need at least 1 node (len(face_radii) >= 2).")

    M = len(layer_bounds) - 1
    if len(k_list) != M or len(rho_list) != M or len(c_list) != M:
        raise ValueError("k_list/rho_list/c_list must have length = number of layers (len(layer_bounds)-1).")

    if Rc_interfaces is None:
        Rc_interfaces = [0.0] * max(M - 1, 0)
    if len(Rc_interfaces) != max(M - 1, 0):
        raise ValueError("Rc_interfaces must have length M-1 (or omit for zeros).")

    k_list = np.asarray(k_list, float)
    rho_list = np.asarray(rho_list, float)
    c_list = np.asarray(c_list, float)

    # nodes at arithmetic midpoints of faces
    node_radii = 0.5 * (face_radii[:-1] + face_radii[1:])
    node_layers = np.array([_find_layer_index(r, layer_bounds) for r in node_radii], dtype=int)

    # heat capacities via exact volume integration per control volume
    C_vals = np.zeros(N, float)
    for i in range(N):
        r_hi = face_radii[i]
        r_lo = face_radii[i + 1]
        V = np.pi * (r_hi ** 2 - r_lo ** 2) * float(L)
        li = node_layers[i]
        C_vals[i] = rho_list[li] * c_list[li] * V
    C = np.diag(C_vals)

    # conductance matrix and boundary injection vectors
    G = np.zeros((N, N), float)
    B_ext = np.zeros(N, float)
    B_in = np.zeros(N, float)

    def connect(i: int, j: int, R: float) -> None:
        if np.isfinite(R) and R > 0.0:
            g = 1.0 / R
            G[i, i] += g
            G[j, j] += g
            G[i, j] -= g
            G[j, i] -= g

    # A) adjacency within same layer
    for i in range(N - 1):
        li, lj = node_layers[i], node_layers[i + 1]
        if li == lj:
            k_layer = k_list[li]
            if use_fvm_impedance:
                r_face = face_radii[i + 1]  # shared face
                R_left = R_seg(node_radii[i], r_face, k_layer, L)
                R_right = R_seg(node_radii[i + 1], r_face, k_layer, L)
                R_total = R_left + R_right
            else:
                R_total = R_seg(node_radii[i], node_radii[i + 1], k_layer, L)
            connect(i, i + 1, R_total)

    # B) cross-layer connections at interfaces
    for i in range(N - 1):
        li, lj = node_layers[i], node_layers[i + 1]
        if li != lj and abs(li - lj) == 1:
            interface_idx = min(li, lj)
            r_if = layer_bounds[interface_idx + 1]
            R_i = R_seg(node_radii[i], r_if, k_list[li], L)
            R_j = R_seg(r_if, node_radii[i + 1], k_list[lj], L)
            R_contact = float(Rc_interfaces[interface_idx])
            connect(i, i + 1, series(R_i, R_contact, R_j))

    # Boundary shunt (outer)
    i_outer = 0
    r_surf_out = float(face_radii[0])
    k_outer = float(k_list[0])

    def outer_total_R(h: float) -> float:
        if outer_bc == "fdm" and (dr_outer_fdm is not None):
            A = 2.0 * np.pi * r_surf_out * float(L)
            R_cond = float(dr_outer_fdm) / (k_outer * A)
            R_conv = R_conv_cyl(h, r_surf_out, L)
            return series(R_cond, R_conv)
        R_cond = R_seg(node_radii[i_outer], r_surf_out, k_outer, L)
        R_conv = R_conv_cyl(h, r_surf_out, L)
        R_rad = R_rad_cyl(eps_rad, T_ref_rad, r_surf_out, L)
        return series(R_cond, parallel(R_conv, R_rad))

    R_ext_total = outer_total_R(h_ext)
    g_ext = 0.0 if (not np.isfinite(R_ext_total) or R_ext_total <= 0.0) else (1.0 / R_ext_total)
    G[i_outer, i_outer] += g_ext
    B_ext[i_outer] = g_ext

    # Boundary shunt (inner)
    i_inner = N - 1
    r_surf_in = float(face_radii[-1])
    k_inner = float(k_list[-1])

    def inner_total_R(h: float) -> float:
        if h <= 0.0:
            return np.inf
        if inner_bc == "fdm" and (dr_inner_fdm is not None):
            A = 2.0 * np.pi * r_surf_in * float(L)
            R_cond = float(dr_inner_fdm) / (k_inner * A)
            R_conv = R_conv_cyl(h, r_surf_in, L)
            return series(R_cond, R_conv)
        R_cond = R_seg(node_radii[i_inner], r_surf_in, k_inner, L)
        R_conv = R_conv_cyl(h, r_surf_in, L)
        return series(R_cond, R_conv)

    R_in_total = inner_total_R(h_in)
    g_in = 0.0 if (not np.isfinite(R_in_total) or R_in_total <= 0.0) else (1.0 / R_in_total)
    G[i_inner, i_inner] += g_in
    B_in[i_inner] = g_in

    info = RCInfo(
        node_radii=node_radii,
        face_radii=face_radii,
        layer_bounds=layer_bounds,
        node_layers=node_layers,
        N_nodes=N,
        N_layers=M,
        use_fvm_impedance=bool(use_fvm_impedance),
    )

    boundary_cache = {
        "g_ext": float(g_ext),
        "g_in": float(g_in),
        "r_surf_out": float(r_surf_out),
        "r_surf_in": float(r_surf_in),
        "k_outer": float(k_outer),
        "k_inner": float(k_inner),
        "L": float(L),
        "eps_rad": float(eps_rad),
        "T_ref_rad": float(T_ref_rad),
        "outer_bc": outer_bc,
        "inner_bc": inner_bc,
        "dr_outer_fdm": None if dr_outer_fdm is None else float(dr_outer_fdm),
        "dr_inner_fdm": None if dr_inner_fdm is None else float(dr_inner_fdm),
        "node_r_outer": float(node_radii[i_outer]),
        "node_r_inner": float(node_radii[i_inner]),
    }

    return C, G, B_ext, B_in, info, boundary_cache


# -------------------------- forward simulator (implicit Euler) --------------------------

def _eval_input(u: Union[Callable[[float], float], np.ndarray, Sequence[Number]], t: np.ndarray) -> np.ndarray:
    """Evaluate input signal u at time grid t."""
    if callable(u):
        return np.array([float(u(tt)) for tt in t], dtype=float)
    u_arr = np.asarray(u, float)
    if u_arr.ndim != 1 or u_arr.shape[0] != t.shape[0]:
        raise ValueError("Input array must be 1D and have same length as time vector t.")
    return u_arr

def simulate_RC(
    C: np.ndarray,
    G: np.ndarray,
    B_ext: np.ndarray,
    B_in: np.ndarray,
    T_env: Union[Callable[[float], float], np.ndarray, Sequence[Number]],
    T_core: Union[Callable[[float], float], np.ndarray, Sequence[Number]],
    T0_nodes: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """
    Implicit Euler simulation:
        (C + dt*G) T_{k+1} = C T_k + dt*(B_ext*T_env_{k+1} + B_in*T_core_{k+1})

    Returns Ts of shape (len(t), N).
    """
    C = np.asarray(C, float)
    G = np.asarray(G, float)
    B_ext = np.asarray(B_ext, float).reshape(-1)
    B_in = np.asarray(B_in, float).reshape(-1)
    t = np.asarray(t, float).reshape(-1)

    N = C.shape[0]
    if C.shape != (N, N) or G.shape != (N, N):
        raise ValueError("C and G must be square (N,N).")
    if B_ext.shape[0] != N or B_in.shape[0] != N:
        raise ValueError("B_ext/B_in length must be N.")
    T = np.asarray(T0_nodes, float).reshape(N)
    if T.shape[0] != N:
        raise ValueError("T0_nodes length must be N.")

    Tenv = _eval_input(T_env, t)
    Tcore = _eval_input(T_core, t)

    Ts = np.zeros((len(t), N), dtype=float)
    Ts[0, :] = T

    dt_vals = np.diff(t)
    if len(dt_vals) == 0:
        return Ts

    const_dt = np.allclose(dt_vals, dt_vals[0])
    if const_dt:
        dt = float(dt_vals[0])
        A = C + dt * G
        for k in range(len(t) - 1):
            rhs = C @ T + dt * (B_ext * Tenv[k + 1] + B_in * Tcore[k + 1])
            T = la.solve(A, rhs)
            Ts[k + 1, :] = T
    else:
        for k in range(len(t) - 1):
            dt = float(t[k + 1] - t[k])
            A = C + dt * G
            rhs = C @ T + dt * (B_ext * Tenv[k + 1] + B_in * Tcore[k + 1])
            T = la.solve(A, rhs)
            Ts[k + 1, :] = T

    return Ts


# -------------------------- High-level OO wrapper --------------------------

class RCModel:
    """
    Layered cylindrical RC model wrapper.

    Example
    -------
    >>> layer_bounds = [r1, r2, r3, r4]   # outer -> inner (3 layers)
    >>> model = RCModel.from_layer_bounds(
    ...     layer_bounds, n_nodes=10,
    ...     k_list=[k1,k2,k3], rho_list=[rho1,rho2,rho3], c_list=[c1,c2,c3],
    ...     h_ext=5000.0, h_in=0.0, use_fvm_impedance=True
    ... )
    >>> t = np.arange(0, 30.0+0.01, 0.01)
    >>> T_inner = model.simulate_inner(t, T_env_func, T_core_func, T0=300.0)
    >>> model.update_h_ext(8000.0)  # only updates G[0,0] and B_ext[0]
    """

    def __init__(
        self,
        C: np.ndarray,
        G: np.ndarray,
        B_ext: np.ndarray,
        B_in: np.ndarray,
        info: RCInfo,
        boundary_cache: Dict[str, float],
    ):
        self.C = np.asarray(C, float)
        self.G = np.asarray(G, float)
        self.B_ext = np.asarray(B_ext, float).reshape(-1)
        self.B_in = np.asarray(B_in, float).reshape(-1)
        self.info = info
        self._bc = dict(boundary_cache)

    # ---------- constructors ----------
    @classmethod
    def from_faces(
        cls,
        face_radii: Sequence[Number],
        layer_bounds: Sequence[Number],
        k_list: Sequence[Number],
        rho_list: Sequence[Number],
        c_list: Sequence[Number],
        **kwargs,
    ) -> "RCModel":
        C, G, B_ext, B_in, info, bc = build_RC_layered_from_faces(
            face_radii=face_radii,
            layer_bounds=layer_bounds,
            k_list=k_list,
            rho_list=rho_list,
            c_list=c_list,
            **kwargs,
        )
        return cls(C, G, B_ext, B_in, info, bc)

    @classmethod
    def from_layer_bounds(
        cls,
        layer_bounds: Sequence[Number],
        n_nodes: int,
        k_list: Sequence[Number],
        rho_list: Sequence[Number],
        c_list: Sequence[Number],
        *,
        spacing: str = "log",
        power_p: float = 2.0,
        power_side: str = "outer",
        **kwargs,
    ) -> "RCModel":
        layer_bounds = np.asarray(layer_bounds, float)
        if spacing == "log":
            faces = generate_face_radii_log(layer_bounds, n_nodes)
        elif spacing == "linear":
            faces = generate_face_radii_linear(layer_bounds, n_nodes)
        elif spacing == "power":
            faces = generate_face_radii_power(layer_bounds, n_nodes, p=power_p, side=power_side)
        else:
            raise ValueError("spacing must be 'log'|'linear'|'power'")
        return cls.from_faces(faces, layer_bounds, k_list, rho_list, c_list, **kwargs)

    # ---------- boundary updates ----------
    def update_h_ext(self, h_ext: float) -> None:
        """
        Update outer convection coefficient efficiently.
        Only updates:
            G[0,0] and B_ext[0]
        """
        h_ext = float(h_ext)
        i_outer = 0

        g_old = float(self._bc.get("g_ext", 0.0))

        r_surf_out = float(self._bc["r_surf_out"])
        k_outer = float(self._bc["k_outer"])
        L = float(self._bc["L"])
        eps_rad = float(self._bc["eps_rad"])
        T_ref_rad = float(self._bc["T_ref_rad"])
        outer_bc = self._bc["outer_bc"]
        dr_outer_fdm = self._bc["dr_outer_fdm"]
        node_r_outer = float(self._bc["node_r_outer"])

        if outer_bc == "fdm" and (dr_outer_fdm is not None):
            A = 2.0 * np.pi * r_surf_out * L
            R_cond = float(dr_outer_fdm) / (k_outer * A)
            R_conv = R_conv_cyl(h_ext, r_surf_out, L)
            R_total = series(R_cond, R_conv)
        else:
            R_cond = R_seg(node_r_outer, r_surf_out, k_outer, L)
            R_conv = R_conv_cyl(h_ext, r_surf_out, L)
            R_rad = R_rad_cyl(eps_rad, T_ref_rad, r_surf_out, L)
            R_total = series(R_cond, parallel(R_conv, R_rad))

        g_new = 0.0 if (not np.isfinite(R_total) or R_total <= 0.0) else (1.0 / R_total)

        self.G[i_outer, i_outer] += (g_new - g_old)
        self.B_ext[i_outer] = g_new
        self._bc["g_ext"] = float(g_new)

    def update_h_in(self, h_in: float) -> None:
        """
        Update inner convection coefficient efficiently (if you use inner convection).
        Only updates:
            G[-1,-1] and B_in[-1]
        """
        h_in = float(h_in)
        i_inner = self.info.N_nodes - 1
        g_old = float(self._bc.get("g_in", 0.0))

        r_surf_in = float(self._bc["r_surf_in"])
        k_inner = float(self._bc["k_inner"])
        L = float(self._bc["L"])
        inner_bc = self._bc["inner_bc"]
        dr_inner_fdm = self._bc["dr_inner_fdm"]
        node_r_inner = float(self._bc["node_r_inner"])

        if h_in <= 0.0:
            g_new = 0.0
        else:
            if inner_bc == "fdm" and (dr_inner_fdm is not None):
                A = 2.0 * np.pi * r_surf_in * L
                R_cond = float(dr_inner_fdm) / (k_inner * A)
                R_conv = R_conv_cyl(h_in, r_surf_in, L)
                R_total = series(R_cond, R_conv)
            else:
                R_cond = R_seg(node_r_inner, r_surf_in, k_inner, L)
                R_conv = R_conv_cyl(h_in, r_surf_in, L)
                R_total = series(R_cond, R_conv)

            g_new = 0.0 if (not np.isfinite(R_total) or R_total <= 0.0) else (1.0 / R_total)

        self.G[i_inner, i_inner] += (g_new - g_old)
        self.B_in[i_inner] = g_new
        self._bc["g_in"] = float(g_new)

    # ---------- simulation helpers ----------

    def simulate_with_h_ext(
        self,
        t: Sequence[Number],
        h_ext: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_env: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_core: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T0: Union[Number, Sequence[Number], np.ndarray],
    ) -> np.ndarray:
        """
        Simulate full temperature field when *outer* convection h_ext is time-varying.

        Notes
        -----
        - We treat h_ext(t) as piecewise-constant on each time step.
        - Only two "structural" quantities depend on h_ext at each step:
            * boundary shunt conductance g_ext(t) affects G[0,0]
            * injection coefficient B_ext[0] = g_ext(t)
          Internally we implement this as a per-step update of:
            A_k = C + dt*(G + (g_k - g0)*E00)
            rhs_k = C T_k + dt*(B_ext*T_env + B_in*T_core + (g_k-g0)*T_env*e0)

        Returns
        -------
        Ts : ndarray, shape (len(t), N)
        """
        t = np.asarray(t, float).reshape(-1)
        N = self.info.N_nodes

        # initial state
        if np.isscalar(T0):
            T = np.full(N, float(T0), dtype=float)
        else:
            T = np.asarray(T0, float).reshape(-1)
            if T.shape[0] != N:
                raise ValueError("T0 must be scalar or length N array.")

        # evaluate inputs
        Tenv = _eval_input(T_env, t)
        Tcore = _eval_input(T_core, t)

        # h_ext could be callable or array
        if callable(h_ext):
            h_arr = np.array([float(h_ext(tt)) for tt in t], dtype=float)
        else:
            h_arr = np.asarray(h_ext, float).reshape(-1)
            if h_arr.shape[0] != t.shape[0]:
                raise ValueError("h_ext array must have same length as time vector t.")

        Ts = np.zeros((len(t), N), dtype=float)
        Ts[0, :] = T

        dt_vals = np.diff(t)
        if len(dt_vals) == 0:
            return Ts

        # base boundary conductance currently embedded in self.G / self.B_ext
        g0 = float(self._bc.get("g_ext", 0.0))

        # constants needed to map h -> g_ext(h)
        r_surf_out = float(self._bc["r_surf_out"])
        k_outer = float(self._bc["k_outer"])
        L = float(self._bc["L"])
        eps_rad = float(self._bc["eps_rad"])
        T_ref_rad = float(self._bc["T_ref_rad"])
        outer_bc = self._bc["outer_bc"]
        dr_outer_fdm = self._bc["dr_outer_fdm"]
        node_r_outer = float(self._bc["node_r_outer"])

        def g_from_h(h: float) -> float:
            h = float(h)
            if outer_bc == "fdm" and (dr_outer_fdm is not None):
                A = 2.0 * np.pi * r_surf_out * L
                R_cond = float(dr_outer_fdm) / (k_outer * A)
                R_conv = R_conv_cyl(h, r_surf_out, L)
                R_total = series(R_cond, R_conv)
            else:
                R_cond = R_seg(node_r_outer, r_surf_out, k_outer, L)
                R_conv = R_conv_cyl(h, r_surf_out, L)
                R_rad = R_rad_cyl(eps_rad, T_ref_rad, r_surf_out, L)
                R_total = series(R_cond, parallel(R_conv, R_rad))
            if (not np.isfinite(R_total)) or R_total <= 0.0:
                return 0.0
            return 1.0 / R_total

        const_dt = np.allclose(dt_vals, dt_vals[0])

        if const_dt:
            dt = float(dt_vals[0])
            A_base = self.C + dt * self.G  # corresponds to g0

            for k in range(len(t) - 1):
                gk = g_from_h(h_arr[k + 1])  # step-end value
                dg = gk - g0

                A = A_base.copy()
                A[0, 0] += dt * dg  # only modified element

                rhs = self.C @ T + dt * (self.B_ext * Tenv[k + 1] + self.B_in * Tcore[k + 1])
                rhs[0] += dt * dg * Tenv[k + 1]  # only modified element

                T = la.solve(A, rhs)
                Ts[k + 1, :] = T
        else:
            for k in range(len(t) - 1):
                dt = float(t[k + 1] - t[k])
                gk = g_from_h(h_arr[k + 1])
                dg = gk - g0

                A = self.C + dt * self.G
                A[0, 0] += dt * dg

                rhs = self.C @ T + dt * (self.B_ext * Tenv[k + 1] + self.B_in * Tcore[k + 1])
                rhs[0] += dt * dg * Tenv[k + 1]

                T = la.solve(A, rhs)
                Ts[k + 1, :] = T

        return Ts

    def simulate_inner_with_h_ext(
        self,
        t: Sequence[Number],
        h_ext: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_env: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_core: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T0: Union[Number, Sequence[Number], np.ndarray],
    ) -> np.ndarray:
        """Convenience wrapper: innermost node temperature when h_ext is time-varying."""
        Ts = self.simulate_with_h_ext(t, h_ext, T_env, T_core, T0)
        return Ts[:, -1].copy()

    def simulate(
        self,
        t: Sequence[Number],
        T_env: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_core: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T0: Union[Number, Sequence[Number], np.ndarray],
    ) -> np.ndarray:
        """
        Simulate full temperature field over time.
        Returns Ts: (len(t), N).
        """
        t = np.asarray(t, float)
        N = self.info.N_nodes

        if np.isscalar(T0):
            T0_nodes = np.full(N, float(T0), dtype=float)
        else:
            T0_nodes = np.asarray(T0, float).reshape(-1)
            if T0_nodes.shape[0] != N:
                raise ValueError("T0 must be scalar or length N array.")

        return simulate_RC(self.C, self.G, self.B_ext, self.B_in, T_env, T_core, T0_nodes, t)

    def simulate_inner(
        self,
        t: Sequence[Number],
        T_env: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_core: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T0: Union[Number, Sequence[Number], np.ndarray],
    ) -> np.ndarray:
        """Return innermost node temperature series (len(t),)."""
        Ts = self.simulate(t, T_env, T_core, T0)
        return Ts[:, -1].copy()

    def simulate_outer(
        self,
        t: Sequence[Number],
        T_env: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T_core: Union[Callable[[float], float], Sequence[Number], np.ndarray],
        T0: Union[Number, Sequence[Number], np.ndarray],
    ) -> np.ndarray:
        """Return outermost node temperature series (len(t),)."""
        Ts = self.simulate(t, T_env, T_core, T0)
        return Ts[:, 0].copy()
