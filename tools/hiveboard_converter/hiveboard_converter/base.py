"""Official HiveBoard single-cell and multi-cell hexagonal base generation & clearance engine.

Implements:
  - Exact asymmetric XY socket fit tolerance matching ``Honeycomb_Panel.stl``:
      * 0.153 mm per side flat-to-flat (0.306 mm total)
      * 0.1765 mm per side point-to-point (0.353 mm total)
    with support for both ``pointy_x`` (official STL frame) and ``pointy_y``
    orientations as well as explicit independent ``(clearance_x_mm, clearance_y_mm)``
    overrides for printer-specific calibration.
  - Watertight single-cell (``1-hex``) and multi-cell cluster bases (``2-hex``,
    ``2-hex-diag``, ``3-hex-triangle``, ``3-hex-linear``, or custom connected axial
    coordinates ``(q, r)``) whose lower plugs (Z in [0, 15] mm) seat directly into
    ``Honeycomb_Panel.stl`` with zero rib interference and whose upper bridge deck
    (Z in [15, 15 + deck_thickness] mm) unifies all cells into a single 2-manifold solid.
  - Exact 2D footprint containment, auto-footprint selection, grounding, and
    optional chamfered transition collar generation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from .constants import (
    AXIAL_NEIGHBOR_OFFSETS,
    DEFAULT_BASE_PATH,
    DEFAULT_MULTICELL_DECK_THICKNESS_MM,
    DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM,
    DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM,
    FOOTPRINT_PRESETS,
    HEX_FACE_NORMALS_POINTY_X_2D,
    HEX_FACE_NORMALS_POINTY_Y_2D,
    HONEYCOMB_CELL_CIRCUMRADIUS_MM,
    HONEYCOMB_CELL_PITCH_MM,
    HONEYCOMB_SOCKET_DEPTH_MM,
    HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM,
    HONEYCOMB_SOCKET_POINT_TO_POINT_MM,
)
from .mesh_ops import boolean_union_watertight, file_sha256, repair_mesh


@dataclass(frozen=True)
class SocketTolerance:
    """Asymmetric XY per-side socket clearance between Honeycomb_Panel and printed base plug.

    Defaults match the exact CAD tolerances measured between ``Honeycomb_Panel.stl``
    and official printed bases:
      - Flat-to-flat clearance:  0.153 mm per side  (0.306 mm total)
      - Point-to-point clearance: 0.1765 mm per side (0.353 mm total)

    In ``pointy_x`` (official STL orientation, pointy along X and flat along Y):
      - X socket span = 88.4530 mm, default clearance_x_mm = 0.1765 mm/side -> plug X = 88.1000 mm
      - Y socket span = 76.6025 mm, default clearance_y_mm = 0.1530 mm/side -> plug Y = 76.2965 mm

    In ``pointy_y`` (flat-to-flat along X, pointy along Y):
      - X socket span = 76.6025 mm, default clearance_x_mm = 0.1530 mm/side -> plug X = 76.2965 mm
      - Y socket span = 88.4530 mm, default clearance_y_mm = 0.1765 mm/side -> plug Y = 88.1000 mm

    Explicit ``clearance_x_mm`` and/or ``clearance_y_mm`` override per-side X and Y
    clearances independently (total clearance = 2 * per_side).
    """

    clearance_x_mm: float | None = None
    clearance_y_mm: float | None = None
    orientation: Literal["pointy_x", "pointy_y"] = "pointy_x"

    @property
    def socket_span_x_mm(self) -> float:
        return (
            HONEYCOMB_SOCKET_POINT_TO_POINT_MM
            if self.orientation == "pointy_x"
            else HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM
        )

    @property
    def socket_span_y_mm(self) -> float:
        return (
            HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM
            if self.orientation == "pointy_x"
            else HONEYCOMB_SOCKET_POINT_TO_POINT_MM
        )

    @property
    def resolved_clearance_x_mm(self) -> float:
        if self.clearance_x_mm is not None:
            return float(self.clearance_x_mm)
        return (
            DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM
            if self.orientation == "pointy_x"
            else DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM
        )

    @property
    def resolved_clearance_y_mm(self) -> float:
        if self.clearance_y_mm is not None:
            return float(self.clearance_y_mm)
        return (
            DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM
            if self.orientation == "pointy_x"
            else DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM
        )

    @property
    def target_plug_span_x_mm(self) -> float:
        val = self.socket_span_x_mm - 2.0 * self.resolved_clearance_x_mm
        if val <= 5.0:
            raise ValueError(f"Socket clearance_x_mm ({self.resolved_clearance_x_mm}) is too large.")
        return val

    @property
    def target_plug_span_y_mm(self) -> float:
        val = self.socket_span_y_mm - 2.0 * self.resolved_clearance_y_mm
        if val <= 5.0:
            raise ValueError(f"Socket clearance_y_mm ({self.resolved_clearance_y_mm}) is too large.")
        return val


@dataclass
class BaseSpecification:
    """Exact measured geometric and topological specification of a 1-hex or multi-cell base."""

    source_file: str
    sha256: str
    detected_source_units: str
    orientation: str
    footprint_name: str
    cells_axial: list[list[int]]
    cell_centers_mm: list[list[float]]
    cell_count: int
    honeycomb_pitch_mm: float
    socket_cavity_span_x_mm: float
    socket_cavity_span_y_mm: float
    socket_clearance_x_per_side_mm: float
    socket_clearance_y_per_side_mm: float
    socket_clearance_x_total_mm: float
    socket_clearance_y_total_mm: float
    plug_span_x_mm: float
    plug_span_y_mm: float
    point_to_point_x_mm: float
    flat_to_flat_y_mm: float
    circumradius_mm: float
    inradius_mm: float
    plug_height_z_mm: float
    deck_thickness_mm: float
    height_z_mm: float
    bottom_plane_z_mm: float
    top_mounting_plane_z_mm: float
    cluster_mount_center_xy_mm: list[float]
    vertex_count: int
    edge_count: int
    triangle_count: int
    euler_characteristic: int
    is_watertight: bool
    is_winding_consistent: bool
    bounds_min_mm: list[float]
    bounds_max_mm: list[float]
    centroid_mm: list[float]
    volume_mm3: float
    surface_area_mm2: float


def parse_cells(
    footprint: str | Sequence[tuple[int, int]] = "1-hex",
) -> tuple[str, list[tuple[int, int]]]:
    """Parse a footprint preset name or custom axial coordinate specification.

    Accepts preset names (``1-hex``, ``2-hex``, ``2-hex-diag``, ``3-hex-triangle``,
    ``3-hex-linear``), semicolon-separated strings (``"0,0;0,1;1,0"``), or
    sequences of ``(q, r)`` integer pairs. Verifies uniqueness and 6-neighbor
    connectivity.
    """
    if isinstance(footprint, str):
        key = footprint.strip().lower()
        if key in FOOTPRINT_PRESETS:
            cells = list(FOOTPRINT_PRESETS[key])
            name = key
        else:
            parts = [p.strip() for p in key.replace(" ", "").split(";") if p.strip()]
            if not parts:
                raise ValueError(f"Empty custom cell specification: {footprint!r}")
            cells = []
            for p in parts:
                toks = p.split(",")
                if len(toks) != 2:
                    raise ValueError(
                        f"Invalid axial coordinate '{p}'. Expected 'q,r' or preset {sorted(FOOTPRINT_PRESETS)}."
                    )
                cells.append((int(toks[0]), int(toks[1])))
            name = f"custom-{len(cells)}hex"
    else:
        cells = [(int(q), int(r)) for q, r in footprint]
        name = f"custom-{len(cells)}hex"
        for pname, pcells in FOOTPRINT_PRESETS.items():
            if set(cells) == set(pcells):
                name = pname
                break

    if not cells:
        raise ValueError("Cell cluster must contain at least one cell.")
    if len(set(cells)) != len(cells):
        raise ValueError(f"Duplicate axial coordinates in cell cluster: {cells}")

    # Verify 6-neighbor edge connectivity via BFS
    cell_set = set(cells)
    visited = {cells[0]}
    queue = deque([cells[0]])
    while queue:
        cq, cr = queue.popleft()
        for dq, dr in AXIAL_NEIGHBOR_OFFSETS:
            nb = (cq + dq, cr + dr)
            if nb in cell_set and nb not in visited:
                visited.add(nb)
                queue.append(nb)
    if len(visited) != len(cell_set):
        raise ValueError(
            f"Multi-cell footprint {cells} is disconnected. All cells must share at least one edge."
        )

    return name, cells


def axial_to_xy_mm(
    q: int,
    r: int,
    orientation: Literal["pointy_x", "pointy_y"] = "pointy_x",
) -> tuple[float, float]:
    """Convert axial honeycomb coordinates (q, r) to exact center (x, y) in mm.

    Matches the exact 7-cell lattice of ``STL/Honeycomb/Honeycomb_Panel.stl``
    with center-to-center pitch ``P = 50 * sqrt(3) = 86.602540 mm``.
    """
    x_px = 1.5 * HONEYCOMB_CELL_CIRCUMRADIUS_MM * float(q)
    y_px = HONEYCOMB_CELL_PITCH_MM * (float(r) + 0.5 * float(q))
    if orientation == "pointy_x":
        return (x_px, y_px)
    # Rotate +90 deg CCW so flat-to-flat is along X and pointy is along Y
    return (-y_px, x_px)


def build_parametric_hex_prism(
    span_x_mm: float,
    span_y_mm: float,
    z_min_mm: float = 0.0,
    z_max_mm: float = HONEYCOMB_SOCKET_DEPTH_MM,
    orientation: Literal["pointy_x", "pointy_y"] = "pointy_x",
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> trimesh.Trimesh:
    """Construct an exact 12-vertex, 20-triangle watertight hexagonal prism."""
    if orientation == "pointy_x":
        angles = np.deg2rad([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
        # Unit pointy-X hex has X in [-1, +1], Y in [-sqrt(3)/2, +sqrt(3)/2]
        ux = np.cos(angles)
        uy = np.sin(angles) / (math.sqrt(3.0) / 2.0)
    else:
        angles = np.deg2rad([30.0, 90.0, 150.0, 210.0, 270.0, 330.0])
        # Unit pointy-Y hex has X in [-sqrt(3)/2, +sqrt(3)/2], Y in [-1, +1]
        ux = np.cos(angles) / (math.sqrt(3.0) / 2.0)
        uy = np.sin(angles)

    hx = center_xy[0] + (0.5 * span_x_mm) * ux
    hy = center_xy[1] + (0.5 * span_y_mm) * uy

    bot = np.column_stack([hx, hy, np.full(6, z_min_mm)])
    top = np.column_stack([hx, hy, np.full(6, z_max_mm)])
    verts = np.vstack([bot, top])

    faces: list[list[int]] = []
    # 6 side quads (12 triangles)
    for i in range(6):
        j = (i + 1) % 6
        faces.append([i, j, 6 + j])
        faces.append([i, 6 + j, 6 + i])
    # Fan triangulation of bottom (4 tris, outward -Z) and top (4 tris, outward +Z)
    for i in range(1, 5):
        faces.append([0, i + 1, i])
        faces.append([6, 6 + i, 6 + i + 1])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def load_single_hex_plug(
    base_path: Path | None = DEFAULT_BASE_PATH,
    tolerance: SocketTolerance | None = None,
) -> tuple[trimesh.Trimesh, str, str, str]:
    """Load official Base.stl/Base.obj (or build analytically) and apply exact XY socket tolerance.

    Returns ``(plug_mesh_mm, source_desc, sha256, detected_units)``.
    """
    tol = tolerance or SocketTolerance()

    if base_path is not None and Path(base_path).exists():
        resolved_path = Path(base_path).resolve()
        loaded = trimesh.load(str(resolved_path), force="mesh")
        if not isinstance(loaded, trimesh.Trimesh):
            raise TypeError(f"Expected single Trimesh from {resolved_path}, got {type(loaded)}")
        mesh = repair_mesh(loaded)
        z_span = float(mesh.extents[2])
        if math.isclose(z_span, 15.0, rel_tol=0.05):
            detected_units, scale_to_mm = "mm", 1.0
        elif math.isclose(z_span, 1.5, rel_tol=0.05):
            detected_units, scale_to_mm = "cm", 10.0
        elif math.isclose(z_span, 0.015, rel_tol=0.05):
            detected_units, scale_to_mm = "m", 1000.0
        else:
            detected_units, scale_to_mm = "mm", 1.0

        if scale_to_mm != 1.0:
            mesh.apply_scale(scale_to_mm)

        # Center at XY = (0, 0) and bottom Z = 0
        bmin, bmax = mesh.bounds
        mesh.apply_translation(
            [-0.5 * float(bmin[0] + bmax[0]), -0.5 * float(bmin[1] + bmax[1]), -float(bmin[2])]
        )
        # Rotate +90 deg if pointy_y requested (official Base.stl is pointy_x)
        if tol.orientation == "pointy_y":
            mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 0, 1]))

        # Scale independently in X and Y to achieve exact target socket clearance
        cur_x, cur_y = float(mesh.extents[0]), float(mesh.extents[1])
        sx = tol.target_plug_span_x_mm / cur_x
        sy = tol.target_plug_span_y_mm / cur_y
        if not (math.isclose(sx, 1.0, rel_tol=1e-7) and math.isclose(sy, 1.0, rel_tol=1e-7)):
            mesh.apply_transform(np.diag([sx, sy, 1.0, 1.0]))

        return mesh, resolved_path.name, file_sha256(resolved_path), detected_units

    mesh = build_parametric_hex_prism(
        span_x_mm=tol.target_plug_span_x_mm,
        span_y_mm=tol.target_plug_span_y_mm,
        z_min_mm=0.0,
        z_max_mm=HONEYCOMB_SOCKET_DEPTH_MM,
        orientation=tol.orientation,
    )
    return mesh, "parametric_hex_base", "parametric", "mm"


def _build_oriented_slab_mm(
    p0: np.ndarray,
    p1: np.ndarray,
    width_mm: float,
    z_min_mm: float,
    z_max_mm: float,
    length_pad_mm: float = 12.0,
) -> trimesh.Trimesh:
    """Build a watertight rectangular bridge slab spanning between two adjacent cell centers."""
    delta = p1 - p0
    dist = float(np.linalg.norm(delta))
    u = delta / dist
    v = np.array([-u[1], u[0]])
    mid = 0.5 * (p0 + p1)
    # Bridge spans the 10.306 mm rib gap and embeds cleanly into both adjacent hex caps
    half_len = 0.5 * min(dist * 0.48, 10.306 + length_pad_mm)
    half_w = 0.5 * width_mm

    corners_2d = np.array(
        [
            mid - half_len * u - half_w * v,
            mid + half_len * u - half_w * v,
            mid + half_len * u + half_w * v,
            mid - half_len * u + half_w * v,
        ]
    )
    bot = np.column_stack([corners_2d, np.full(4, z_min_mm)])
    top = np.column_stack([corners_2d, np.full(4, z_max_mm)])
    verts = np.vstack([bot, top])
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-Z)
            [4, 5, 6], [4, 6, 7],  # top (+Z)
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    slab = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if slab.volume < 0.0:
        slab.invert()
    return slab


def _build_tri_junction_slab_mm(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    z_min_mm: float,
    z_max_mm: float,
) -> trimesh.Trimesh:
    """Fill the small central tri-junction gap between 3 mutually adjacent cells on the upper deck."""
    pts = np.array([p0, p1, p2], dtype=np.float64)
    # Ensure CCW ordering
    cross = (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1]) - (pts[1, 1] - pts[0, 1]) * (pts[2, 0] - pts[0, 0])
    if cross < 0:
        pts = pts[[0, 2, 1]]
    bot = np.column_stack([pts, np.full(3, z_min_mm)])
    top = np.column_stack([pts, np.full(3, z_max_mm)])
    verts = np.vstack([bot, top])
    faces = np.array(
        [
            [0, 2, 1],
            [3, 4, 5],
            [0, 1, 4], [0, 4, 3],
            [1, 2, 5], [1, 5, 4],
            [2, 0, 3], [2, 3, 5],
        ],
        dtype=np.int64,
    )
    slab = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if slab.volume < 0.0:
        slab.invert()
    return slab


def build_cluster_base(
    footprint: str | Sequence[tuple[int, int]] = "1-hex",
    tolerance: SocketTolerance | None = None,
    deck_thickness_mm: float | None = None,
    base_path: Path | None = DEFAULT_BASE_PATH,
) -> tuple[trimesh.Trimesh, BaseSpecification]:
    """Build a watertight 1-hex or multi-cell HiveBoard base and return its exact specification.

    - For ``1-hex`` (single cell): uses ``deck_thickness_mm = 0.0`` by default so
      the base matches the exact 15.0 mm official ``Base.stl`` plug.
    - For multi-cell clusters (``len(cells) >= 2``): generates individual
      socket-cleared hexagonal plugs in ``Z in [0.0, 15.0] mm`` aligned to the
      exact ``86.60254 mm`` honeycomb pitch, unified by a flush upper bridge deck
      in ``Z in [15.0, 15.0 + deck_thickness_mm] mm`` (default ``4.0 mm``) that
      clears the 10.0 mm inter-cell honeycomb ribs with zero interference.
    """
    tol = tolerance or SocketTolerance()
    fp_name, cells = parse_cells(footprint)
    plug_template, src_name, sha, det_units = load_single_hex_plug(base_path=base_path, tolerance=tol)

    plug_h = float(plug_template.extents[2])
    if deck_thickness_mm is None:
        deck_h = 0.0 if len(cells) == 1 else DEFAULT_MULTICELL_DECK_THICKNESS_MM
    else:
        deck_h = float(deck_thickness_mm)
        if len(cells) > 1 and deck_h <= 0.0:
            raise ValueError("Multi-cell clusters require deck_thickness_mm > 0.0 to unify plugs.")

    centers = [axial_to_xy_mm(q, r, orientation=tol.orientation) for q, r in cells]
    plug_x = float(plug_template.extents[0])
    plug_y = float(plug_template.extents[1])

    if len(cells) == 1 and deck_h == 0.0:
        cx, cy = centers[0]
        mesh = plug_template.copy()
        if abs(cx) > 1e-9 or abs(cy) > 1e-9:
            mesh.apply_translation([cx, cy, 0.0])
    else:
        parts: list[trimesh.Trimesh] = []
        cap_embed = 0.25  # overlap into plug top for clean manifold CSG union
        # 1. Individual socket plugs (Z in [0, 15.0] mm) + matching deck caps
        for cx, cy in centers:
            plug = plug_template.copy()
            plug.apply_translation([cx, cy, 0.0])
            parts.append(plug)

            if deck_h > 0.0:
                cap = build_parametric_hex_prism(
                    span_x_mm=plug_x,
                    span_y_mm=plug_y,
                    z_min_mm=plug_h - cap_embed,
                    z_max_mm=plug_h + deck_h,
                    orientation=tol.orientation,
                    center_xy=(cx, cy),
                )
                parts.append(cap)

        # 2. Adjacent inter-cell bridge slabs strictly at Z in [15.0, 15.0 + deck_h] mm
        #    (bottom at Z = 15.000 mm guarantees zero collision with 10 mm honeycomb ribs!)
        edge_len = 0.5 * (plug_x if tol.orientation == "pointy_x" else plug_y)
        bridge_width = edge_len * 0.94  # cleanly flush within the flat hex edge
        cell_to_center = {c: np.array(xy, dtype=np.float64) for c, xy in zip(cells, centers)}
        adj_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for c1 in cells:
            for dq, dr in AXIAL_NEIGHBOR_OFFSETS:
                c2 = (c1[0] + dq, c1[1] + dr)
                if c2 in cell_to_center and c1 < c2:
                    adj_pairs.add((c1, c2))
                    parts.append(
                        _build_oriented_slab_mm(
                            cell_to_center[c1],
                            cell_to_center[c2],
                            width_mm=bridge_width,
                            z_min_mm=plug_h,
                            z_max_mm=plug_h + deck_h,
                        )
                    )

        # 3. Fill any mutually adjacent 3-cell triangles on the upper deck
        cell_list = list(cells)
        for i in range(len(cell_list)):
            for j in range(i + 1, len(cell_list)):
                if (min(cell_list[i], cell_list[j]), max(cell_list[i], cell_list[j])) not in adj_pairs:
                    continue
                for k in range(j + 1, len(cell_list)):
                    p_ik = (min(cell_list[i], cell_list[k]), max(cell_list[i], cell_list[k]))
                    p_jk = (min(cell_list[j], cell_list[k]), max(cell_list[j], cell_list[k]))
                    if p_ik in adj_pairs and p_jk in adj_pairs:
                        parts.append(
                            _build_tri_junction_slab_mm(
                                cell_to_center[cell_list[i]],
                                cell_to_center[cell_list[j]],
                                cell_to_center[cell_list[k]],
                                z_min_mm=plug_h,
                                z_max_mm=plug_h + deck_h,
                            )
                        )

        mesh = boolean_union_watertight(parts)

    bmin, bmax = mesh.bounds
    ext = bmax - bmin
    mount_center = np.mean(np.asarray(centers, dtype=np.float64), axis=0)
    ptp_mm = plug_x if tol.orientation == "pointy_x" else plug_y
    ftf_mm = plug_y if tol.orientation == "pointy_x" else plug_x

    v_cnt = len(mesh.vertices)
    e_cnt = len(mesh.edges_unique)
    f_cnt = len(mesh.faces)

    spec = BaseSpecification(
        source_file=src_name,
        sha256=sha,
        detected_source_units=det_units,
        orientation=tol.orientation,
        footprint_name=fp_name,
        cells_axial=[[int(q), int(r)] for q, r in cells],
        cell_centers_mm=[[float(cx), float(cy)] for cx, cy in centers],
        cell_count=len(cells),
        honeycomb_pitch_mm=float(HONEYCOMB_CELL_PITCH_MM),
        socket_cavity_span_x_mm=float(tol.socket_span_x_mm),
        socket_cavity_span_y_mm=float(tol.socket_span_y_mm),
        socket_clearance_x_per_side_mm=float(tol.resolved_clearance_x_mm),
        socket_clearance_y_per_side_mm=float(tol.resolved_clearance_y_mm),
        socket_clearance_x_total_mm=float(2.0 * tol.resolved_clearance_x_mm),
        socket_clearance_y_total_mm=float(2.0 * tol.resolved_clearance_y_mm),
        plug_span_x_mm=float(plug_x),
        plug_span_y_mm=float(plug_y),
        point_to_point_x_mm=float(ptp_mm),
        flat_to_flat_y_mm=float(ftf_mm),
        circumradius_mm=float(0.5 * ptp_mm),
        inradius_mm=float(0.5 * ftf_mm),
        plug_height_z_mm=float(plug_h),
        deck_thickness_mm=float(deck_h),
        height_z_mm=float(ext[2]),
        bottom_plane_z_mm=float(bmin[2]),
        top_mounting_plane_z_mm=float(bmax[2]),
        cluster_mount_center_xy_mm=[float(mount_center[0]), float(mount_center[1])],
        vertex_count=int(v_cnt),
        edge_count=int(e_cnt),
        triangle_count=int(f_cnt),
        euler_characteristic=int(v_cnt - e_cnt + f_cnt),
        is_watertight=bool(mesh.is_watertight),
        is_winding_consistent=bool(mesh.is_winding_consistent),
        bounds_min_mm=[float(x) for x in bmin],
        bounds_max_mm=[float(x) for x in bmax],
        centroid_mm=[float(x) for x in mesh.center_mass],
        volume_mm3=float(mesh.volume),
        surface_area_mm2=float(mesh.area),
    )
    return mesh, spec


def build_base_convex_colliders_mm(base_spec: BaseSpecification) -> list[trimesh.Trimesh]:
    """Return exact, non-overhanging convex decomposition pieces for any 1-hex or multi-cell base.

    Every piece is an exact convex watertight prism matching the true hexagonal base
    geometry with zero corner overhang beyond the 38.15 mm flat-to-flat inradius and
    zero interference with ``STL/Honeycomb/Honeycomb_Panel.stl``:
      - ``1-hex``: 1 exact convex hexagonal prism (Z in [0, plug_height_z_mm]).
      - Multi-cell: 1 exact convex hexagonal prism per cell (Z in [0, height_z_mm])
        plus 1 convex rectangular bridge slab per adjacent cell pair and 1 convex
        triangular prism per mutually adjacent 3-cell junction (strictly at
        Z in [plug_height_z_mm, height_z_mm], clearing the 15 mm honeycomb ribs).
    """
    cells = [tuple(int(v) for v in c) for c in base_spec.cells_axial]
    centers = [np.asarray(xy, dtype=np.float64) for xy in base_spec.cell_centers_mm]
    orientation: Literal["pointy_x", "pointy_y"] = (
        "pointy_y" if base_spec.orientation == "pointy_y" else "pointy_x"
    )
    plug_x = float(base_spec.plug_span_x_mm)
    plug_y = float(base_spec.plug_span_y_mm)
    plug_h = float(base_spec.plug_height_z_mm)
    total_h = float(base_spec.top_mounting_plane_z_mm)
    z0 = float(base_spec.bottom_plane_z_mm)

    pieces: list[trimesh.Trimesh] = []
    for cx, cy in centers:
        prism = build_parametric_hex_prism(
            span_x_mm=plug_x,
            span_y_mm=plug_y,
            z_min_mm=z0,
            z_max_mm=total_h,
            orientation=orientation,
            center_xy=(float(cx), float(cy)),
        )
        pieces.append(prism)

    if len(cells) > 1 and total_h > plug_h + 1e-6:
        edge_len = 0.5 * (plug_x if orientation == "pointy_x" else plug_y)
        bridge_width = edge_len * 0.94
        cell_to_center = dict(zip(cells, centers))
        adj_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for c1 in cells:
            for dq, dr in AXIAL_NEIGHBOR_OFFSETS:
                c2 = (c1[0] + dq, c1[1] + dr)
                if c2 in cell_to_center and c1 < c2:
                    adj_pairs.add((c1, c2))
                    pieces.append(
                        _build_oriented_slab_mm(
                            cell_to_center[c1],
                            cell_to_center[c2],
                            width_mm=bridge_width,
                            z_min_mm=plug_h,
                            z_max_mm=total_h,
                        )
                    )

        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                if (min(cells[i], cells[j]), max(cells[i], cells[j])) not in adj_pairs:
                    continue
                for k in range(j + 1, len(cells)):
                    p_ik = (min(cells[i], cells[k]), max(cells[i], cells[k]))
                    p_jk = (min(cells[j], cells[k]), max(cells[j], cells[k]))
                    if p_ik in adj_pairs and p_jk in adj_pairs:
                        pieces.append(
                            _build_tri_junction_slab_mm(
                                cell_to_center[cells[i]],
                                cell_to_center[cells[j]],
                                cell_to_center[cells[k]],
                                z_min_mm=plug_h,
                                z_max_mm=total_h,
                            )
                        )

    return pieces


def load_hiveboard_base(
    base_path: Path = DEFAULT_BASE_PATH,
    tolerance: SocketTolerance | None = None,
    mounting_tolerance_mm: float = 0.0,
) -> tuple[trimesh.Trimesh, BaseSpecification]:
    """Convenience single-cell loader preserving backwards compatibility with v0.1 API."""
    if tolerance is None and mounting_tolerance_mm != 0.0:
        # Radial face-normal extra inset
        extra_flat = float(mounting_tolerance_mm)
        extra_point = extra_flat * 2.0 / math.sqrt(3.0)
        tolerance = SocketTolerance(
            clearance_x_mm=DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM + extra_point,
            clearance_y_mm=DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM + extra_flat,
            orientation="pointy_x",
        )
    return build_cluster_base(
        footprint="1-hex",
        tolerance=tolerance,
        deck_thickness_mm=0.0,
        base_path=base_path,
    )


# ---------------------------------------------------------------------------
# Exact Single-Cell & Multi-Cell Footprint Containment + Grounding
# ---------------------------------------------------------------------------


def hex_footprint_max_apothem(
    points_xy: np.ndarray,
    orientation: Literal["pointy_x", "pointy_y"] = "pointy_x",
) -> float:
    """Compute exact required single-cell hexagonal inradius (apothem) to contain points_xy."""
    normals = (
        HEX_FACE_NORMALS_POINTY_X_2D
        if orientation == "pointy_x"
        else HEX_FACE_NORMALS_POINTY_Y_2D
    )
    proj = points_xy @ normals.T
    return float(np.max(proj))


def cluster_min_wall_clearance_mm(
    points_xy: np.ndarray,
    base_spec: BaseSpecification,
) -> float:
    """Compute exact minimum signed clearance (mm) of points_xy inside the 1-hex or multi-cell deck.

    Positive values mean every point lies strictly inside the base deck footprint
    by at least that margin; negative values indicate overhang past the deck edge.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    normals = (
        HEX_FACE_NORMALS_POINTY_X_2D
        if base_spec.orientation == "pointy_x"
        else HEX_FACE_NORMALS_POINTY_Y_2D
    )
    centers = [np.asarray(c, dtype=np.float64) for c in base_spec.cell_centers_mm]
    r_in = base_spec.inradius_mm

    if len(centers) == 1:
        local = pts - centers[0]
        max_ap = float(np.max(local @ normals.T))
        return float(r_in - max_ap)

    # For multi-cell deck, a point's signed clearance inside the union of convex deck
    # regions (each cell hexagon + each adjacent bridge rectangle + tri-junction hulls)
    # is max_region(clearance_in_region(p)).
    best_per_pt = np.full(len(pts), -1e9, dtype=np.float64)

    # 1. Each individual cell hexagon
    for c in centers:
        d_hex = r_in - np.max((pts - c) @ normals.T, axis=1)
        best_per_pt = np.maximum(best_per_pt, d_hex)

    # 2. Adjacent inter-cell bridge rectangles
    edge_len = base_spec.circumradius_mm
    half_w = 0.5 * edge_len * 0.94
    cells = [tuple(c) for c in base_spec.cells_axial]
    cell_map = dict(zip(cells, centers))
    adj_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for c1 in cells:
        for dq, dr in AXIAL_NEIGHBOR_OFFSETS:
            c2 = (c1[0] + dq, c1[1] + dr)
            if c2 in cell_map and c1 < c2:
                adj_pairs.add((c1, c2))
                p0, p1 = cell_map[c1], cell_map[c2]
                delta = p1 - p0
                dist = float(np.linalg.norm(delta))
                u = delta / dist
                v = np.array([-u[1], u[0]])
                mid = 0.5 * (p0 + p1)
                rel = pts - mid
                proj_u = np.abs(rel @ u)
                proj_v = np.abs(rel @ v)
                d_bridge = np.minimum(0.5 * dist - proj_u, half_w - proj_v)
                best_per_pt = np.maximum(best_per_pt, d_bridge)

    # 3. Mutually adjacent 3-cell triangles
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            if (min(cells[i], cells[j]), max(cells[i], cells[j])) not in adj_pairs:
                continue
            for k in range(j + 1, len(cells)):
                p_ik = (min(cells[i], cells[k]), max(cells[i], cells[k]))
                p_jk = (min(cells[j], cells[k]), max(cells[j], cells[k]))
                if p_ik in adj_pairs and p_jk in adj_pairs:
                    tri = np.array([cell_map[cells[i]], cell_map[cells[j]], cell_map[cells[k]]])
                    tri_c = tri.mean(axis=0)
                    d_tri = np.full(len(pts), 1e9, dtype=np.float64)
                    for a_idx in range(3):
                        pa = tri[a_idx]
                        pb = tri[(a_idx + 1) % 3]
                        e = pb - pa
                        n_out = np.array([e[1], -e[0]])
                        n_out /= np.linalg.norm(n_out)
                        if np.dot(n_out, tri_c - pa) > 0:
                            n_out = -n_out
                        d_edge = -((pts - pa) @ n_out)
                        d_tri = np.minimum(d_tri, d_edge)
                    best_per_pt = np.maximum(best_per_pt, d_tri)

    return float(np.min(best_per_pt))


def cluster_major_axis_angle_rad(base_spec: BaseSpecification) -> float:
    """Return the optimal XY alignment angle (radians) for a 1-hex or multi-cell cluster."""
    if base_spec.cell_count == 1:
        return 0.0 if base_spec.orientation == "pointy_x" else math.pi / 2.0
    pts = np.asarray(base_spec.cell_centers_mm, dtype=np.float64)
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] <= eigvals[0] * 1.05:
        return 0.0 if base_spec.orientation == "pointy_x" else math.pi / 2.0
    major = eigvecs[:, 1]
    return float(math.atan2(major[1], major[0]))


def select_auto_footprint(
    mesh_mm: trimesh.Trimesh,
    tolerance: SocketTolerance | None = None,
    clearance_margin_mm: float = 3.0,
    base_path: Path | None = DEFAULT_BASE_PATH,
) -> str:
    """Choose the smallest canonical footprint preset that fits the real-scale asset."""
    bmin, bmax = mesh_mm.bounds
    xy_centered = mesh_mm.vertices[:, :2] - 0.5 * (bmin[:2] + bmax[:2])
    for preset in ("1-hex", "2-hex", "3-hex-triangle", "3-hex-linear"):
        _, spec = build_cluster_base(footprint=preset, tolerance=tolerance, base_path=base_path)
        angle = cluster_major_axis_angle_rad(spec)
        # Try aligning major axis to cluster major axis
        cov = np.cov(xy_centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[1] > eigvals[0] * 1.02:
            maj = eigvecs[:, 1]
            cur_ang = math.atan2(float(maj[1]), float(maj[0]))
            rot = angle - cur_ang
        else:
            rot = 0.0
        c, s = math.cos(rot), math.sin(rot)
        R = np.array([[c, -s], [s, c]])
        test_pts = (xy_centered @ R.T) + np.asarray(spec.cluster_mount_center_xy_mm)
        if cluster_min_wall_clearance_mm(test_pts, spec) >= clearance_margin_mm - 1e-3:
            return preset
    return "3-hex-triangle"


def ground_and_fit_to_cluster(
    mesh: trimesh.Trimesh,
    base_spec: BaseSpecification,
    scale_mode: Literal["shrink_to_fit", "fit", "none"] = "shrink_to_fit",
    clearance_margin_mm: float = 3.0,
    max_height_mm: float | None = None,
    collar_height_mm: float = 0.0,
    mounting_embed_mm: float = 0.25,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Center asset over cluster mount center, fit within footprint clearance, and ground on base."""
    m = mesh.copy()
    mount_xy = np.asarray(base_spec.cluster_mount_center_xy_mm, dtype=np.float64)

    bmin, bmax = m.bounds
    xy_center = 0.5 * (bmin[:2] + bmax[:2])
    m.apply_translation([-float(xy_center[0]), -float(xy_center[1]), -float(bmin[2])])

    local_xy = m.vertices[:, :2]
    current_height = float(m.extents[2])

    # Compute exact maximum scale factor keeping every point >= clearance_margin_mm inside deck
    def _clearance_at_scale(sc: float) -> float:
        return cluster_min_wall_clearance_mm(local_xy * sc + mount_xy, base_spec)

    if base_spec.cell_count == 1:
        allowed_inradius = base_spec.inradius_mm - clearance_margin_mm
        if allowed_inradius <= 1.0:
            raise ValueError(
                f"clearance_margin_mm ({clearance_margin_mm}) exceeds base inradius ({base_spec.inradius_mm:.3f})."
            )
        req_inradius = hex_footprint_max_apothem(local_xy, orientation=base_spec.orientation)  # type: ignore[arg-type]
        max_fit_scale = allowed_inradius / req_inradius
    else:
        # Monotonic bisection over uniform XY scale around mount_xy
        lo, hi = 1e-4, 20.0
        while _clearance_at_scale(hi) >= clearance_margin_mm:
            hi *= 2.0
            if hi > 1e4:
                break
        for _ in range(42):
            mid = 0.5 * (lo + hi)
            if _clearance_at_scale(mid) >= clearance_margin_mm:
                lo = mid
            else:
                hi = mid
        max_fit_scale = lo

    scale_factor = 1.0
    if scale_mode == "fit":
        scale_factor = max_fit_scale
    elif scale_mode == "shrink_to_fit":
        if max_fit_scale < 1.0:
            scale_factor = max_fit_scale
    elif scale_mode == "none":
        scale_factor = 1.0
    else:
        raise ValueError(f"Unsupported scale_mode: {scale_mode}")

    if max_height_mm is not None and current_height * scale_factor > max_height_mm:
        scale_factor = min(scale_factor, max_height_mm / current_height)

    if not math.isclose(scale_factor, 1.0, rel_tol=1e-9):
        m.apply_scale(scale_factor)

    # Place centered over mount_xy and grounded at nominal_mount_z - mounting_embed_mm
    bmin, bmax = m.bounds
    xy_center = 0.5 * (bmin[:2] + bmax[:2])
    nominal_mount_z = base_spec.top_mounting_plane_z_mm + max(0.0, collar_height_mm)
    target_bottom_z = nominal_mount_z - mounting_embed_mm
    m.apply_translation(
        [
            float(mount_xy[0] - xy_center[0]),
            float(mount_xy[1] - xy_center[1]),
            float(target_bottom_z - bmin[2]),
        ]
    )

    actual_clearance_mm = cluster_min_wall_clearance_mm(m.vertices[:, :2], base_spec)
    fits_footprint = bool(actual_clearance_mm >= -1e-3)
    meets_margin = bool(actual_clearance_mm >= clearance_margin_mm - 1e-2)
    req_ap = (
        hex_footprint_max_apothem(m.vertices[:, :2] - mount_xy, orientation=base_spec.orientation)  # type: ignore[arg-type]
        if base_spec.cell_count == 1
        else float(base_spec.inradius_mm - actual_clearance_mm)
    )

    report = {
        "footprint_name": base_spec.footprint_name,
        "cell_count": base_spec.cell_count,
        "scale_mode": scale_mode,
        "uniform_scale_applied": float(scale_factor),
        "allowed_inradius_mm": float(base_spec.inradius_mm - clearance_margin_mm),
        "required_inradius_mm": float(req_ap),
        "min_hex_wall_clearance_mm": float(actual_clearance_mm),
        "requested_clearance_margin_mm": float(clearance_margin_mm),
        "fits_footprint": fits_footprint,
        "fits_single_hex_cell": bool(fits_footprint and base_spec.cell_count == 1),
        "meets_clearance_margin": meets_margin,
        "nominal_asset_mount_z_mm": float(nominal_mount_z),
        "boolean_embed_mm": float(mounting_embed_mm),
    }
    return m, report


def build_transition_collar(
    asset_mesh: trimesh.Trimesh,
    base_spec: BaseSpecification,
    collar_height_mm: float,
    collar_bevel_mm: float = 1.0,
    collar_radial_pad_mm: float = 1.5,
    embed_mm: float = 0.25,
    clearance_margin_mm: float = 1.5,
) -> trimesh.Trimesh:
    """Build a chamfered printable transition collar bridging base mount plane -> asset bottom."""
    bmin_z = float(asset_mesh.bounds[0, 2])
    z_height = float(asset_mesh.extents[2])
    slice_thresh = bmin_z + max(1.0, 0.08 * z_height)
    bottom_pts = asset_mesh.vertices[asset_mesh.vertices[:, 2] <= slice_thresh, :2]
    if len(bottom_pts) < 3:
        bottom_pts = asset_mesh.vertices[:, :2]

    hull = ConvexHull(bottom_pts)
    hull_pts = bottom_pts[hull.vertices]
    center = hull_pts.mean(axis=0)
    min_pad_clearance = max(0.5, clearance_margin_mm * 0.5)

    def _offset_and_clamp(pts: np.ndarray, pad: float) -> np.ndarray:
        vecs = pts - center
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        expanded = pts + pad * (vecs / norms)
        if cluster_min_wall_clearance_mm(expanded, base_spec) < min_pad_clearance:
            lo, hi = 0.0, 1.0
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                cand = pts + (pad * mid) * (vecs / norms)
                if cluster_min_wall_clearance_mm(cand, base_spec) >= min_pad_clearance:
                    lo = mid
                else:
                    hi = mid
            expanded = pts + (pad * lo) * (vecs / norms)
        return expanded

    top_poly = _offset_and_clamp(hull_pts, collar_radial_pad_mm)
    bot_poly = _offset_and_clamp(hull_pts, collar_radial_pad_mm + max(0.0, collar_bevel_mm))

    z0 = base_spec.top_mounting_plane_z_mm - embed_mm
    z1 = base_spec.top_mounting_plane_z_mm + collar_height_mm + embed_mm
    n = len(top_poly)

    verts = np.vstack(
        [
            np.column_stack([bot_poly, np.full(n, z0)]),
            np.column_stack([top_poly, np.full(n, z1)]),
            np.array([[center[0], center[1], z0], [center[0], center[1], z1]]),
        ]
    )
    bot_center_idx = 2 * n
    top_center_idx = 2 * n + 1

    faces: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([bot_center_idx, j, i])
        faces.append([top_center_idx, n + i, n + j])

    collar = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    if collar.volume < 0.0:
        collar.invert()
    return collar
