"""Manifold-guaranteed mesh hygiene, CSG booleans, orientation, and OBJ/MTL utilities."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Literal

import manifold3d
import numpy as np
import trimesh


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Clean duplicate/seam vertices, degenerate faces, holes, and outward winding."""
    m = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=True,
    )
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    if not m.is_winding_consistent:
        trimesh.repair.fix_winding(m)
    trimesh.repair.fix_normals(m)
    if m.is_watertight and m.volume < 0.0:
        m.invert()
    return m


def trimesh_to_manifold(mesh: trimesh.Trimesh) -> manifold3d.Manifold:
    """Convert a watertight Trimesh into a verified manifold3d.Manifold."""
    m = repair_mesh(mesh)
    verts = np.ascontiguousarray(m.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(m.faces, dtype=np.uint32)
    m_mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
    m_mesh.merge()
    mani = manifold3d.Manifold(m_mesh)
    if mani.status() != manifold3d.Error.NoError:
        # Fallback: quantize vertices slightly to heal near-coincident floating seams
        verts64 = np.round(m.vertices, 5).astype(np.float32)
        m_mesh2 = manifold3d.Mesh(vert_properties=np.ascontiguousarray(verts64), tri_verts=faces)
        m_mesh2.merge()
        mani = manifold3d.Manifold(m_mesh2)
    return mani


def manifold_to_trimesh(mani: manifold3d.Manifold) -> trimesh.Trimesh:
    """Convert a manifold3d.Manifold back into a clean outward-oriented Trimesh."""
    status = mani.status()
    if status != manifold3d.Error.NoError:
        raise RuntimeError(f"Manifold geometry invalid with status: {status}")
    out_mesh = mani.to_mesh()
    verts = np.asarray(out_mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(out_mesh.tri_verts, dtype=np.int64)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if len(tm.faces) > 0 and tm.is_watertight and tm.volume < 0.0:
        tm.invert()
    return tm


def boolean_union_watertight(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Compute a guaranteed-watertight, 2-manifold boolean union of solid meshes."""
    if not meshes:
        raise ValueError("boolean_union_watertight requires at least one mesh.")
    if len(meshes) == 1:
        return repair_mesh(meshes[0])

    manifolds = [trimesh_to_manifold(m) for m in meshes]
    acc = manifolds[0]
    for nxt in manifolds[1:]:
        acc = acc + nxt

    result = manifold_to_trimesh(acc)
    if not result.is_watertight:
        raise RuntimeError("Post-union mesh failed watertightness verification.")
    return result


def boolean_difference_watertight(a: trimesh.Trimesh, b: trimesh.Trimesh) -> trimesh.Trimesh:
    """Compute a guaranteed-watertight, 2-manifold boolean difference (a - b)."""
    ma = trimesh_to_manifold(a)
    mb = trimesh_to_manifold(b)
    result = manifold_to_trimesh(ma - mb)
    if not result.is_watertight:
        raise RuntimeError("Post-difference mesh failed watertightness verification.")
    return result


def boolean_intersection_volume(a: trimesh.Trimesh, b: trimesh.Trimesh) -> float:
    """Return the exact boolean intersection volume between two solid meshes."""
    ma = trimesh_to_manifold(a)
    mb = trimesh_to_manifold(b)
    inter = ma ^ mb
    if inter.status() != manifold3d.Error.NoError:
        raise RuntimeError(f"Manifold intersection failed: {inter.status()}")
    return float(inter.volume())


def load_input_mesh(
    asset_path: Path,
    input_units: Literal["auto", "mm", "cm", "m"] = "auto",
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Load an arbitrary .stl, .obj, or .ply mesh, normalize to mm, and repair hygiene."""
    asset_path = Path(asset_path).resolve()
    if not asset_path.exists():
        raise FileNotFoundError(f"Input asset file not found: {asset_path}")
    if asset_path.suffix.lower() not in {".stl", ".obj", ".ply"}:
        raise ValueError(
            f"Unsupported mesh format '{asset_path.suffix}'. Expected .stl, .obj, or .ply."
        )

    loaded = trimesh.load(str(asset_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise TypeError(f"Could not extract triangular mesh from {asset_path}.")

    mesh = repair_mesh(mesh)

    raw_extents = [float(x) for x in mesh.extents]
    max_raw = float(np.max(mesh.extents))
    if max_raw <= 0.0:
        raise ValueError("Input mesh has zero spatial extent.")

    if input_units == "auto":
        # Robotics/YCB meshes in SI meters typically have max extent < 1.5 m;
        # CAD meshes in mm typically have max extent >= 5.0 mm.
        if max_raw < 1.5:
            resolved_units = "m"
            unit_scale = 1000.0
        else:
            resolved_units = "mm"
            unit_scale = 1.0
    elif input_units == "m":
        resolved_units = "m"
        unit_scale = 1000.0
    elif input_units == "cm":
        resolved_units = "cm"
        unit_scale = 10.0
    elif input_units == "mm":
        resolved_units = "mm"
        unit_scale = 1.0
    else:
        raise ValueError(f"Unknown input_units: {input_units}")

    if unit_scale != 1.0:
        mesh.apply_scale(unit_scale)

    info = {
        "source_path": asset_path.name,
        "raw_extents": raw_extents,
        "resolved_input_units": resolved_units,
        "unit_scale_to_mm": unit_scale,
        "input_watertight": bool(mesh.is_watertight),
        "input_triangles": int(len(mesh.faces)),
        "input_vertices": int(len(mesh.vertices)),
    }
    return mesh, info


def align_xy_principal_axis(mesh: trimesh.Trimesh, target_angle_rad: float = 0.0) -> np.ndarray:
    """Return a 4x4 Z-rotation aligning the mesh's major XY principal axis to target_angle_rad."""
    xy = mesh.vertices[:, :2]
    xy_centered = xy - xy.mean(axis=0)
    cov = np.cov(xy_centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] <= eigvals[0] * 1.02:
        return np.eye(4)
    major = eigvecs[:, 1]
    angle = math.atan2(float(major[1]), float(major[0]))
    return trimesh.transformations.rotation_matrix(target_angle_rad - angle, [0.0, 0.0, 1.0])


def normalize_orientation(
    mesh: trimesh.Trimesh,
    mode: Literal["pca_xy", "pca_upright", "stable_pose", "preserve"] = "pca_xy",
    target_xy_angle_rad: float = 0.0,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Normalize asset orientation according to the requested strategy."""
    m = mesh.copy()
    T = np.eye(4)

    if mode == "preserve":
        return m, T

    if mode == "pca_xy":
        R_z = align_xy_principal_axis(m, target_angle_rad=target_xy_angle_rad)
        m.apply_transform(R_z)
        return m, R_z

    if mode == "pca_upright":
        pts = m.vertices - m.vertices.mean(axis=0)
        cov = np.cov(pts.T)
        _, eigvecs = np.linalg.eigh(cov)
        z_axis = eigvecs[:, 2]
        x_axis = eigvecs[:, 1]
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        x_axis = np.cross(y_axis, z_axis)
        R3 = np.vstack([x_axis, y_axis, z_axis])
        if np.linalg.det(R3) < 0:
            R3[1, :] *= -1.0
        T_pca = np.eye(4)
        T_pca[:3, :3] = R3
        m.apply_transform(T_pca)
        z_mid = 0.5 * (m.bounds[0, 2] + m.bounds[1, 2])
        if m.center_mass[2] > z_mid + 1e-3:
            flip = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
            m.apply_transform(flip)
            T_pca = flip @ T_pca
        if abs(target_xy_angle_rad) > 1e-6:
            R_z = align_xy_principal_axis(m, target_angle_rad=target_xy_angle_rad)
            m.apply_transform(R_z)
            T_pca = R_z @ T_pca
        return m, T_pca

    if mode == "stable_pose":
        transforms, probs = trimesh.poses.compute_stable_poses(m, n_samples=1)
        if len(transforms) > 0:
            best_idx = int(np.argmax(probs))
            T_pose = transforms[best_idx]
            m.apply_transform(T_pose)
            R_z = align_xy_principal_axis(m, target_angle_rad=target_xy_angle_rad)
            m.apply_transform(R_z)
            T = R_z @ T_pose
        return m, T

    raise ValueError(f"Unsupported orientation_mode: {mode}")


def write_obj_with_mtl(
    mesh_m: trimesh.Trimesh,
    obj_path: Path,
    mtl_path: Path,
    material_name: str = "hiveboard_pla",
    diffuse_rgb: tuple[float, float, float] = (0.68, 0.72, 0.78),
) -> None:
    """Export a clean Wavefront OBJ (SI meters) with an accompanying MTL material file."""
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_text = (
        "# HiveBoard Simulation Visual Material\n"
        f"newmtl {material_name}\n"
        f"Kd {diffuse_rgb[0]:.6f} {diffuse_rgb[1]:.6f} {diffuse_rgb[2]:.6f}\n"
        "Ka 0.100000 0.100000 0.100000\n"
        "Ks 0.250000 0.250000 0.250000\n"
        "Ns 40.0\n"
        "d 1.0\n"
    )
    mtl_path.write_text(mtl_text, encoding="utf-8")

    verts = np.asarray(mesh_m.vertices, dtype=np.float64)
    vnormals = np.asarray(mesh_m.vertex_normals, dtype=np.float64)
    faces = np.asarray(mesh_m.faces, dtype=np.int64)

    lines = [
        "# HiveBoard Simulation Visual Mesh (Units: meters, Z-up)",
        f"mtllib {mtl_path.name}",
        f"o {obj_path.stem}",
        f"usemtl {material_name}",
    ]
    for v in verts:
        lines.append(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}")
    for vn in vnormals:
        lines.append(f"vn {vn[0]:.5f} {vn[1]:.5f} {vn[2]:.5f}")
    for f in faces:
        i1, i2, i3 = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {i1}//{i1} {i2}//{i2} {i3}//{i3}")

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
