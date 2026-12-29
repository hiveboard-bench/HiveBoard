"""Exact analytical tetrahedral inertial integration and multi-material composition.

Implements closed-form tetrahedral volume integration (Tonon 2004 / Mirtich 1996)
in SI units (kg, m, kg*m^2), Parallel-Axis Theorem (Steiner) composition for
two-material mounted assemblies (e.g., real YCB object + PLA HiveBoard base),
and eigen-decomposition into principal moments + right-handed quaternion for
OpenUSD ``UsdPhysics.MassAPI``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import trimesh

from .constants import DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL


@dataclass
class InertialProperties:
    """Exact rigid-body inertial properties in SI units (kg, m, kg*m^2)."""

    volume_m3: float
    volume_cm3: float
    mass_kg: float
    density_effective_kg_m3: float
    center_of_mass_m: list[float]
    center_of_mass_mm: list[float]
    inertia_tensor_com_kg_m2: list[list[float]]
    ixx: float
    ixy: float
    ixz: float
    iyy: float
    iyz: float
    izz: float
    principal_moments_kg_m2: list[float]
    principal_axes_quat_wxyz: list[float]
    is_symmetric: bool
    is_positive_definite: bool
    satisfies_triangle_inequality: bool


def _rotation_matrix_to_quat_wxyz(R: np.ndarray) -> list[float]:
    """Convert a proper 3x3 rotation matrix (det=+1) to a unit quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=np.float64)
    if np.linalg.det(R) < 0.0:
        R = R.copy()
        R[:, 2] *= -1.0
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-16, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-16, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-16, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    q /= nrm
    if q[0] < 0.0:
        q = -q
    return [float(v) for v in q]


def _build_inertial_dataclass(
    volume_m3: float,
    mass_kg: float,
    com_m: np.ndarray,
    I_com: np.ndarray,
) -> InertialProperties:
    I_com = 0.5 * (I_com + I_com.T)
    eigvals, eigvecs = np.linalg.eigh(I_com)
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 2] *= -1.0
    quat_wxyz = _rotation_matrix_to_quat_wxyz(eigvecs)

    is_sym = bool(np.allclose(I_com, I_com.T, atol=1e-15))
    is_pd = bool(np.all(eigvals > 0.0))
    tri_ok = bool(
        (eigvals[0] + eigvals[1] > eigvals[2] * (1.0 - 1e-9))
        and (eigvals[1] + eigvals[2] > eigvals[0] * (1.0 - 1e-9))
        and (eigvals[2] + eigvals[0] > eigvals[1] * (1.0 - 1e-9))
    )

    return InertialProperties(
        volume_m3=float(volume_m3),
        volume_cm3=float(volume_m3 * 1e6),
        mass_kg=float(mass_kg),
        density_effective_kg_m3=float(mass_kg / volume_m3),
        center_of_mass_m=[float(x) for x in com_m],
        center_of_mass_mm=[float(x * 1e3) for x in com_m],
        inertia_tensor_com_kg_m2=[[float(v) for v in row] for row in I_com],
        ixx=float(I_com[0, 0]),
        ixy=float(I_com[0, 1]),
        ixz=float(I_com[0, 2]),
        iyy=float(I_com[1, 1]),
        iyz=float(I_com[1, 2]),
        izz=float(I_com[2, 2]),
        principal_moments_kg_m2=[float(e) for e in eigvals],
        principal_axes_quat_wxyz=quat_wxyz,
        is_symmetric=is_sym,
        is_positive_definite=is_pd,
        satisfies_triangle_inequality=tri_ok,
    )


def compute_exact_inertial_properties(
    mesh_mm: trimesh.Trimesh,
    density_kg_m3: float = DEFAULT_PLA_DENSITY_KG_M3,
    infill_factor: float = DEFAULT_PLA_EFFECTIVE_INFILL,
    target_mass_kg: float | None = None,
    min_mass_kg: float | None = None,
) -> InertialProperties:
    """Compute exact mass, COM, and 3x3 inertia tensor via tetrahedral integration."""
    if not mesh_mm.is_watertight:
        raise ValueError("Exact tetrahedral inertia integration requires a watertight mesh.")

    verts_m = np.asarray(mesh_mm.vertices, dtype=np.float64) * 1e-3
    faces = np.asarray(mesh_mm.faces, dtype=np.int64)

    v0 = verts_m[faces[:, 0]]
    v1 = verts_m[faces[:, 1]]
    v2 = verts_m[faces[:, 2]]

    cross12 = np.cross(v1, v2)
    det = np.einsum("ij,ij->i", v0, cross12)
    total_vol_m3 = float(np.sum(det) / 6.0)
    if total_vol_m3 < 0.0:
        v1, v2 = v2, v1
        det = -det
        total_vol_m3 = -total_vol_m3

    if total_vol_m3 <= 0.0:
        raise ValueError("Mesh has non-positive volume; cannot compute inertia.")

    com_m = np.sum(det[:, None] * (v0 + v1 + v2), axis=0) / (24.0 * total_vol_m3)

    p0 = v0 - com_m
    p1 = v1 - com_m
    p2 = v2 - com_m

    s = p0 + p1 + p2
    w = det / 120.0
    cov = (
        np.einsum("i,ij,ik->jk", w, s, s)
        + np.einsum("i,ij,ik->jk", w, p0, p0)
        + np.einsum("i,ij,ik->jk", w, p1, p1)
        + np.einsum("i,ij,ik->jk", w, p2, p2)
    )
    cov = 0.5 * (cov + cov.T)

    if target_mass_kg is not None:
        if target_mass_kg <= 0.0:
            raise ValueError("target_mass_kg must be strictly positive.")
        mass_kg = float(target_mass_kg)
    else:
        effective_density = float(density_kg_m3) * float(infill_factor)
        if effective_density <= 0.0:
            raise ValueError("Effective density must be strictly positive.")
        mass_kg = effective_density * total_vol_m3
        if min_mass_kg is not None and mass_kg < min_mass_kg:
            mass_kg = float(min_mass_kg)

    effective_density = mass_kg / total_vol_m3
    trace_cov = float(np.trace(cov))
    I_com = effective_density * (trace_cov * np.eye(3) - cov)
    return _build_inertial_dataclass(total_vol_m3, mass_kg, com_m, I_com)


def combine_inertial_properties(components: list[InertialProperties]) -> InertialProperties:
    """Combine multiple rigid-body InertialProperties analytically via Parallel-Axis Theorem."""
    if not components:
        raise ValueError("combine_inertial_properties requires at least one component.")
    if len(components) == 1:
        return components[0]

    total_mass = sum(c.mass_kg for c in components)
    total_vol = sum(c.volume_m3 for c in components)
    if total_mass <= 0.0 or total_vol <= 0.0:
        raise ValueError("Combined mass and volume must be strictly positive.")

    com_m = sum(c.mass_kg * np.asarray(c.center_of_mass_m, dtype=np.float64) for c in components) / total_mass
    I_total = np.zeros((3, 3), dtype=np.float64)
    for c in components:
        I_k = np.asarray(c.inertia_tensor_com_kg_m2, dtype=np.float64)
        d = np.asarray(c.center_of_mass_m, dtype=np.float64) - com_m
        I_total += I_k + c.mass_kg * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))

    return _build_inertial_dataclass(total_vol, total_mass, com_m, I_total)
