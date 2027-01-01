"""Manifold-guaranteed mesh hygiene, CSG booleans, orientation, and OBJ/MTL utilities."""

from __future__ import annotations

import hashlib
import heapq
import math
from pathlib import Path
from typing import Any, Literal

import manifold3d
import numpy as np
from scipy.spatial import ConvexHull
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


def _unique_hull_planes(hull_tm: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Extract deduplicated outward half-space planes (normals, offsets) of a convex hull."""
    normals = np.asarray(hull_tm.face_normals, dtype=np.float64)
    origins = np.asarray(hull_tm.triangles[:, 0, :], dtype=np.float64)
    offsets = np.einsum("ij,ij->i", normals, origins)
    kept_n: list[np.ndarray] = []
    kept_d: list[float] = []
    for n, d in zip(normals, offsets):
        norm_len = float(np.linalg.norm(n))
        if norm_len < 1e-9:
            continue
        nu = n / norm_len
        du = float(d / norm_len)
        dup = False
        for kn, kd in zip(kept_n, kept_d):
            if float(np.dot(nu, kn)) > 0.9995 and abs(du - kd) < 1e-3:
                dup = True
                break
        if not dup:
            kept_n.append(nu)
            kept_d.append(du)
    if not kept_n:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(kept_n, dtype=np.float64), np.asarray(kept_d, dtype=np.float64)


def _piece_concavity_metrics(
    mani: manifold3d.Manifold,
) -> tuple[float, float, float, float, np.ndarray, manifold3d.Manifold]:
    """Measure (vol, hull_vol, concavity_ratio, max_depth_mm, deepest_pt, hull_mani)."""
    vol = float(mani.volume())
    hull_mani = mani.hull()
    hull_vol = float(hull_mani.volume())
    concav_vol = max(0.0, hull_vol - vol)
    concav_ratio = concav_vol / max(hull_vol, 1e-9)

    p_verts = np.asarray(mani.to_mesh().vert_properties[:, :3], dtype=np.float64)
    if len(p_verts) == 0:
        return vol, hull_vol, concav_ratio, 0.0, np.zeros(3), hull_mani

    hull_tm = manifold_to_trimesh(hull_mani)
    normals, offsets = _unique_hull_planes(hull_tm)
    if len(normals) == 0:
        return vol, hull_vol, concav_ratio, 0.0, p_verts.mean(axis=0), hull_mani

    # Signed inward distance of every vertex of `mani` to the nearest face of `hull_mani`
    # Inside the convex hull: offsets - v @ normals.T >= 0.
    dists = offsets[None, :] - p_verts @ normals.T
    min_dists = np.min(dists, axis=1)
    best_idx = int(np.argmax(min_dists))
    max_depth = float(max(0.0, min_dists[best_idx]))
    deepest_pt = p_verts[best_idx].copy()
    return vol, hull_vol, concav_ratio, max_depth, deepest_pt, hull_mani


def _plane_contact_span_2d(pts: np.ndarray, normal: np.ndarray, offset: float, tol_mm: float = 0.25) -> float:
    """Estimate the 2D planar support area of vertices lying within tol_mm of a plane."""
    if len(pts) < 3:
        return 0.0
    signed = pts @ normal - offset
    on_plane = pts[np.abs(signed) <= tol_mm]
    if len(on_plane) < 3:
        return 0.0
    # Build orthonormal tangent basis (u, v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(normal, u)
    uv = np.column_stack([on_plane @ u, on_plane @ v])
    spans = uv.max(axis=0) - uv.min(axis=0)
    if float(np.min(spans)) < 1.5:
        return 0.0
    try:
        return float(ConvexHull(uv).volume)  # In 2D, ConvexHull.volume is area
    except Exception:
        return float(spans[0] * spans[1] * 0.5)


def _deduplicate_planes(
    planes: list[tuple[np.ndarray, float]],
    angle_cos_tol: float = 0.996,
    dist_tol_mm: float = 0.35,
) -> list[tuple[np.ndarray, float]]:
    """Deduplicate candidate splitting planes (unit normal, signed offset)."""
    kept: list[tuple[np.ndarray, float]] = []
    for n, d in planes:
        nlen = float(np.linalg.norm(n))
        if nlen < 1e-9:
            continue
        nu = np.asarray(n, dtype=np.float64) / nlen
        du = float(d / nlen)
        # Canonical sign: first non-tiny component positive
        for comp in nu:
            if abs(comp) > 1e-6:
                if comp < 0.0:
                    nu = -nu
                    du = -du
                break
        dup = False
        for kn, kd in kept:
            dot = float(np.dot(nu, kn))
            if abs(dot) > angle_cos_tol and abs(du - (kd if dot >= 0 else -kd)) < dist_tol_mm:
                dup = True
                break
        if not dup:
            kept.append((nu, du))
    return kept


def _pca_axes(pts: np.ndarray) -> list[np.ndarray]:
    """Return sorted unit principal axes of a 3D point cloud."""
    if len(pts) < 4:
        return []
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
        return []
    _, eigvecs = np.linalg.eigh(cov)
    return [eigvecs[:, 2], eigvecs[:, 1], eigvecs[:, 0]]


def decompose_convex_watertight_mm(
    mesh_mm: trimesh.Trimesh,
    max_concavity_ratio: float = 0.035,
    max_concavity_depth_mm: float = 1.5,
    max_pieces: int = 36,
    min_piece_volume_mm3: float = 1.0,
) -> list[trimesh.Trimesh]:
    """Deterministic, dependency-free cavity-guided exact convex decomposition in mm.

    Uses ``manifold3d`` exact CSG differences (``hull(P) - P``) and exact plane splits
    (``split_by_plane``) with a two-phase cavity-guided heuristic:
      1. Peel convex solid caps backed by real planar faces of the largest cavity
         (e.g., cleanly isolating the solid floor of a cup, mug, or bowl at its
         exact interior floor height).
      2. Best-first cavity-guided splitting (priority queue ordered by worst residual
         concavity) selecting planes that minimize ``sum(E_i) + 0.15 * max(E_i)``,
         handling both open concavities (handles, flared walls, L-brackets) and
         closed annular rings/cavities without ever capping open interiors.

    Returns a list of watertight, outward-oriented, positive-volume convex Trimeshes.
    """
    base_mani = trimesh_to_manifold(mesh_mm)
    if base_mani.is_empty() or float(base_mani.volume()) <= min_piece_volume_mm3:
        hull = mesh_mm.convex_hull.copy()
        if hull.volume < 0.0:
            hull.invert()
        return [hull]

    initial_comps = [c for c in base_mani.decompose() if float(c.volume()) > min_piece_volume_mm3]
    if not initial_comps:
        hull = mesh_mm.convex_hull.copy()
        if hull.volume < 0.0:
            hull.invert()
        return [hull]

    def _is_convex_enough(ratio: float, depth: float) -> bool:
        if ratio <= max_concavity_ratio and depth <= max_concavity_depth_mm:
            return True
        # Avoid over-splitting solid bodies with shallow cosmetic dimples (e.g., 1.8 mm can lid recess)
        if ratio <= 0.015 and depth <= 2.2:
            return True
        return False

    def _priority(vol: float, hull_vol: float, ratio: float, depth: float) -> float:
        cav_vol = max(0.0, hull_vol - vol)
        # Prioritize severe volumetric concavities first, then deep surface intrusions
        depth_weight = (max(0.0, depth - max_concavity_depth_mm) ** 3) * 12.0
        return -(cav_vol + depth_weight)

    finished: list[manifold3d.Manifold] = []
    # Heap items: (priority, tie_id, mani, vol, hull_vol, ratio, depth, deepest_pt, hull_mani)
    heap: list[tuple[float, int, manifold3d.Manifold, float, float, float, float, np.ndarray, manifold3d.Manifold]] = []
    seq = 0

    for comp in initial_comps:
        vol, hvol, ratio, depth, dpt, hmani = _piece_concavity_metrics(comp)
        if _is_convex_enough(ratio, depth):
            finished.append(comp)
        else:
            heapq.heappush(heap, (_priority(vol, hvol, ratio, depth), seq, comp, vol, hvol, ratio, depth, dpt, hmani))
            seq += 1

    cardinal_axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    inv_s2 = 1.0 / math.sqrt(2.0)
    diag_axes = [
        np.array([inv_s2, inv_s2, 0.0]),
        np.array([inv_s2, -inv_s2, 0.0]),
        np.array([inv_s2, 0.0, inv_s2]),
        np.array([inv_s2, 0.0, -inv_s2]),
        np.array([0.0, inv_s2, inv_s2]),
        np.array([0.0, inv_s2, -inv_s2]),
    ]

    while heap and (len(finished) + len(heap)) < max_pieces:
        _, _, mani, vol, hvol, ratio, depth, deepest_pt, hull_mani = heapq.heappop(heap)
        parent_excess = max(0.0, hvol - vol)
        p_verts = np.asarray(mani.to_mesh().vert_properties[:, :3], dtype=np.float64)
        p_centroid = p_verts.mean(axis=0)

        # Compute exact concavity volume C = hull(P) \ P and select its largest component
        cav_mani = hull_mani - mani
        cav_comps = [c for c in cav_mani.decompose() if float(c.volume()) > 0.1]
        if not cav_comps:
            finished.append(mani)
            continue
        cav_comps.sort(key=lambda c: float(c.volume()), reverse=True)
        c_max = cav_comps[0]
        c_verts = np.asarray(c_max.to_mesh().vert_properties[:, :3], dtype=np.float64)
        if len(c_verts) < 4:
            finished.append(mani)
            continue

        c_centroid = c_verts.mean(axis=0)
        c_bmin = c_verts.min(axis=0)
        c_bmax = c_verts.max(axis=0)
        c_pca = _pca_axes(c_verts)
        p_pca = _pca_axes(p_verts)

        # ------------------------------------------------------------------
        # Phase 1: Clean convex solid-cap peel along planar faces of C_max
        # (e.g., separates solid cup/mug/bowl floor cleanly in 1 piece)
        # ------------------------------------------------------------------
        peel_candidates: list[tuple[np.ndarray, float]] = []
        for ax_idx, ax in enumerate(cardinal_axes):
            peel_candidates.append((ax, float(c_bmin[ax_idx])))
            peel_candidates.append((ax, float(c_bmax[ax_idx])))
        for ax in c_pca:
            proj = c_verts @ ax
            peel_candidates.append((ax, float(proj.min())))
            peel_candidates.append((ax, float(proj.max())))
        peel_candidates = _deduplicate_planes(peel_candidates)

        best_peel_comps: list[manifold3d.Manifold] | None = None
        best_peel_score = -1.0
        for n, d in peel_candidates:
            support_area = _plane_contact_span_2d(c_verts, n, d, tol_mm=0.25)
            if support_area < 20.0:  # Must be a true planar face of the cavity, not a tangent line
                continue
            pos, neg = mani.split_by_plane(n.tolist(), float(d))
            if pos.is_empty() or neg.is_empty():
                continue
            v_pos, v_neg = float(pos.volume()), float(neg.volume())
            if min(v_pos, v_neg) < max(min_piece_volume_mm3, 0.015 * vol):
                continue
            pos_comps = [c for c in pos.decompose() if float(c.volume()) > min_piece_volume_mm3]
            neg_comps = [c for c in neg.decompose() if float(c.volume()) > min_piece_volume_mm3]
            if not pos_comps or not neg_comps:
                continue

            # Check whether either side consists solely of convex pieces
            side_peeled_vol = 0.0
            all_comps = pos_comps + neg_comps
            total_exc = 0.0
            for side_comps in (pos_comps, neg_comps):
                side_ok = True
                side_v = 0.0
                for sc in side_comps:
                    sv, shv, srat, sdep, _, _ = _piece_concavity_metrics(sc)
                    total_exc += max(0.0, shv - sv)
                    side_v += sv
                    if not _is_convex_enough(srat, sdep):
                        side_ok = False
                if side_ok:
                    side_peeled_vol = max(side_peeled_vol, side_v)

            if side_peeled_vol > 0.0 and total_exc <= parent_excess * 1.005 + 1.0:
                peel_score = (parent_excess - total_exc) + 0.5 * side_peeled_vol + 2.0 * support_area
                if peel_score > best_peel_score:
                    best_peel_score = peel_score
                    best_peel_comps = all_comps

        if best_peel_comps is not None:
            for child in best_peel_comps:
                cv, chv, crat, cdep, cdpt, chm = _piece_concavity_metrics(child)
                if _is_convex_enough(crat, cdep):
                    finished.append(child)
                else:
                    heapq.heappush(heap, (_priority(cv, chv, crat, cdep), seq, child, cv, chv, crat, cdep, cdpt, chm))
                    seq += 1
            continue

        # ------------------------------------------------------------------
        # Phase 2: General cavity-guided best-plane split
        # ------------------------------------------------------------------
        raw_planes: list[tuple[np.ndarray, float]] = []
        for ax in cardinal_axes:
            raw_planes.append((ax, float(np.dot(ax, c_centroid))))
            raw_planes.append((ax, float(np.dot(ax, deepest_pt))))
            raw_planes.append((ax, float(np.dot(ax, p_centroid))))
        for ax in diag_axes:
            raw_planes.append((ax, float(np.dot(ax, c_centroid))))
        for ax in c_pca:
            raw_planes.append((ax, float(np.dot(ax, c_centroid))))
            raw_planes.append((ax, float(np.dot(ax, deepest_pt))))
        for ax in p_pca:
            raw_planes.append((ax, float(np.dot(ax, p_centroid))))
            raw_planes.append((ax, float(np.dot(ax, c_centroid))))
        for ax_idx, ax in enumerate(cardinal_axes):
            raw_planes.append((ax, float(c_bmin[ax_idx])))
            raw_planes.append((ax, float(c_bmax[ax_idx])))

        candidates = _deduplicate_planes(raw_planes)

        best_comps: list[manifold3d.Manifold] | None = None
        # Baseline score of keeping parent unsplit:
        parent_score = parent_excess + 0.15 * parent_excess
        best_score = parent_score * 0.999

        for n, d in candidates:
            pos, neg = mani.split_by_plane(n.tolist(), float(d))
            if pos.is_empty() or neg.is_empty():
                continue
            v_pos, v_neg = float(pos.volume()), float(neg.volume())
            if min(v_pos, v_neg) < max(min_piece_volume_mm3, 0.008 * vol):
                continue
            comps = [
                c
                for c in (pos.decompose() + neg.decompose())
                if float(c.volume()) > min_piece_volume_mm3
            ]
            if len(comps) < 2:
                continue

            excs = [max(0.0, float(c.hull().volume()) - float(c.volume())) for c in comps]
            e_sum = float(sum(excs))
            e_max = float(max(excs))
            imbalance = abs(v_pos - v_neg) / max(vol, 1e-9)
            shard_pen = 0.002 * parent_excess * max(0, len(comps) - 2)
            score = e_sum + 0.15 * e_max + 0.005 * parent_excess * imbalance + shard_pen

            if score < best_score:
                best_score = score
                best_comps = comps

        if best_comps is None:
            finished.append(mani)
            continue

        for child in best_comps:
            cv, chv, crat, cdep, cdpt, chm = _piece_concavity_metrics(child)
            if _is_convex_enough(crat, cdep):
                finished.append(child)
            else:
                heapq.heappush(heap, (_priority(cv, chv, crat, cdep), seq, child, cv, chv, crat, cdep, cdpt, chm))
                seq += 1

    # Flush remaining pieces on heap into finished list
    while heap:
        finished.append(heapq.heappop(heap)[2])

    result_hulls: list[trimesh.Trimesh] = []
    for piece in finished:
        if piece.is_empty() or float(piece.volume()) <= min_piece_volume_mm3:
            continue
        hm = manifold_to_trimesh(piece.hull())
        if len(hm.vertices) < 4 or len(hm.faces) < 4:
            continue
        if hm.is_watertight and hm.volume < 0.0:
            hm.invert()
        if hm.is_watertight and hm.volume > min_piece_volume_mm3 * 0.5:
            result_hulls.append(hm)

    if not result_hulls:
        hull = mesh_mm.convex_hull.copy()
        if hull.volume < 0.0:
            hull.invert()
        result_hulls.append(hull)

    return result_hulls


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
