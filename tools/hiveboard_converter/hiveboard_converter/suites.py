"""Curated YCB Everyday Object Suite & Articulated NIST Assembly Task Board Suite.

Provides deterministic, self-contained procedural CAD generators (zero third-party
binary licensing encumbrances) producing:
  - Subset A (6 YCB-compatible everyday objects across 1-hex, 2-hex, and 3-hex
    triangle footprints with real YCB physical masses + PLA base inertia).
  - Subset B (5 articulated multi-body NIST Assembly Task Board inspired mechanisms
    across 1-hex and 2-hex bases with individual 3D-printable STLs, URDF, OpenUSD
    .usda, and MuJoCo MJCF .xml).
  - Clean multi-view overview renders (`preview_ycb_suite.png`, `preview_nist_suite.png`).
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .base import SocketTolerance, build_cluster_base
from .constants import (
    DEFAULT_BASE_PATH,
    DEFAULT_PLA_DENSITY_KG_M3,
    DEFAULT_PLA_EFFECTIVE_INFILL,
)
from .converter import ConverterConfig, HiveBoardConverter, YCB_REFERENCE_MASS_KG
from .exporters import (
    AssemblySpec,
    CollisionPrimitive,
    JointSpec,
    LinkSpec,
    export_all_simulation_formats,
    rpy_to_rotation_matrix,
)
from .inertia import InertialProperties, compute_exact_inertial_properties
from .mesh_ops import boolean_difference_watertight, boolean_union_watertight


# ---------------------------------------------------------------------------
# Subset A: Curated YCB-Compatible Everyday Object Geometry Builders (mm)
# ---------------------------------------------------------------------------


def build_ycb_tomato_soup_can_mm() -> trimesh.Trimesh:
    """005_tomato_soup_can: canonical YCB 66 mm dia x 101 mm tall steel can with rolled chimes."""
    body = trimesh.creation.cylinder(radius=32.8, height=96.0, sections=36)
    body.apply_translation([0.0, 0.0, 50.5])

    bot_chime = trimesh.creation.cylinder(radius=33.3, height=3.2, sections=36)
    bot_chime.apply_translation([0.0, 0.0, 1.6])

    top_chime = trimesh.creation.cylinder(radius=33.3, height=3.2, sections=36)
    top_chime.apply_translation([0.0, 0.0, 99.4])

    can = boolean_union_watertight([body, bot_chime, top_chime])
    # Shallow recessed top lid well
    top_recess = trimesh.creation.cylinder(radius=30.0, height=4.0, sections=32)
    top_recess.apply_translation([0.0, 0.0, 101.2])
    return boolean_difference_watertight(can, top_recess)


def build_ycb_mug_mm() -> trimesh.Trimesh:
    """025_mug: hollow ceramic coffee mug with clipped torus D-handle (off-axis to exercise pca_xy)."""
    outer_r, inner_r, height, base_t = 25.5, 21.0, 72.0, 7.0
    outer_cyl = trimesh.creation.cylinder(radius=outer_r, height=height, sections=36)
    outer_cyl.apply_translation([0.0, 0.0, height / 2.0])

    cav_h = height - base_t + 5.0
    inner_cyl = trimesh.creation.cylinder(radius=inner_r, height=cav_h, sections=36)
    inner_cyl.apply_translation([0.0, 0.0, base_t + cav_h / 2.0])
    cup = boolean_difference_watertight(outer_cyl, inner_cyl)

    torus = trimesh.creation.torus(
        major_radius=18.0, minor_radius=4.1, major_sections=32, minor_sections=14
    )
    torus.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    torus.apply_translation([outer_r - 2.0, 0.0, height * 0.52])

    clip_cyl = trimesh.creation.cylinder(radius=inner_r + 0.4, height=height + 10.0, sections=36)
    clip_cyl.apply_translation([0.0, 0.0, height / 2.0])
    handle = boolean_difference_watertight(torus, clip_cyl)

    mug = boolean_union_watertight([cup, handle])
    # Deliberately rotated 32 deg off-axis to demonstrate automatic XY-PCA alignment
    mug.apply_transform(trimesh.transformations.rotation_matrix(math.radians(32.0), [0, 0, 1]))
    return mug


def build_ycb_mustard_bottle_mm() -> trimesh.Trimesh:
    """006_mustard_bottle: contoured squeeze bottle with tapered shoulder and conical spout cap."""
    # Oval-chamfered rectangular body via 2D hull loft
    def _oval_ring(rx: float, ry: float, z: float, n: int = 24) -> np.ndarray:
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        # Superellipse exponent 1.5 for authentic flat-sided squeeze bottle cross-section
        ca, sa = np.cos(ang), np.sin(ang)
        x = rx * np.sign(ca) * (np.abs(ca) ** 0.72)
        y = ry * np.sign(sa) * (np.abs(sa) ** 0.72)
        return np.column_stack([x, y, np.full(n, z)])

    body_pts = np.vstack([_oval_ring(27.0, 18.0, 0.0), _oval_ring(27.0, 18.0, 92.0)])
    body = trimesh.convex.convex_hull(body_pts)

    shoulder_pts = np.vstack([_oval_ring(27.0, 18.0, 90.0), _oval_ring(11.5, 11.5, 112.0)])
    shoulder = trimesh.convex.convex_hull(shoulder_pts)

    cap_base = trimesh.creation.cylinder(radius=12.5, height=12.0, sections=24)
    cap_base.apply_translation([0.0, 0.0, 116.5])

    spout_pts = np.vstack([_oval_ring(9.5, 9.5, 121.0, 20), _oval_ring(3.2, 3.2, 138.0, 20)])
    spout = trimesh.convex.convex_hull(spout_pts)

    return boolean_union_watertight([body, shoulder, cap_base, spout])


def build_ycb_sugar_box_mm() -> trimesh.Trimesh:
    """004_sugar_box: canonical 89 x 38 x 175 mm chamfered carton (requires 2-hex at 1:1 scale)."""
    # Chamfered cuboid via convex hull of inset corner points
    hx, hy, hz = 44.5, 19.0, 87.5
    ch = 2.0
    pts = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append([sx * (hx - ch), sy * hy, sz * hz + hz])
                pts.append([sx * hx, sy * (hy - ch), sz * hz + hz])
                pts.append([sx * hx, sy * hy, sz * (hz - ch) + hz])
    box = trimesh.convex.convex_hull(np.asarray(pts))
    return box


def build_ycb_power_drill_mm() -> trimesh.Trimesh:
    """035_power_drill: cordless drill with battery pack, angled pistol grip, motor barrel & 3-jaw chuck."""
    # Battery pack foot (sits flush on collar / 2-hex deck)
    battery = trimesh.creation.box(extents=[52.0, 82.0, 28.0])
    battery.apply_translation([0.0, 0.0, 14.0])

    # Angled ergonomic pistol grip rising from battery to motor barrel
    grip_pts = np.array(
        [
            [-14.0, -18.0, 26.0], [14.0, -18.0, 26.0], [14.0, 14.0, 26.0], [-14.0, 14.0, 26.0],
            [-13.0, -28.0, 96.0], [13.0, -28.0, 96.0], [13.0, 2.0, 96.0], [-13.0, 2.0, 96.0],
        ]
    )
    grip = trimesh.convex.convex_hull(grip_pts)

    # Horizontal cylindrical motor barrel aligned along Y (2-hex major axis)
    barrel = trimesh.creation.cylinder(radius=24.0, height=106.0, sections=28)
    barrel.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    barrel.apply_translation([0.0, -2.0, 110.0])

    # Torque adjustment collar
    clutch = trimesh.creation.cylinder(radius=20.0, height=18.0, sections=24)
    clutch.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    clutch.apply_translation([0.0, 56.0, 110.0])

    # Tapered 3-jaw drill chuck
    ang = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    c_back = np.column_stack([15.5 * np.cos(ang), np.full(24, 63.0), 110.0 + 15.5 * np.sin(ang)])
    c_tip = np.column_stack([9.5 * np.cos(ang), np.full(24, 88.0), 110.0 + 9.5 * np.sin(ang)])
    chuck = trimesh.convex.convex_hull(np.vstack([c_back, c_tip]))

    # Trigger finger guard loop block
    trigger = trimesh.creation.box(extents=[10.0, 18.0, 18.0])
    trigger.apply_translation([0.0, 10.0, 82.0])

    return boolean_union_watertight([battery, grip, barrel, clutch, chuck, trigger])


def build_ycb_bowl_mm() -> trimesh.Trimesh:
    """024_bowl: canonical wide concave YCB bowl (152 mm rim dia x 52 mm tall; requires 3-hex triangle)."""
    n = 40
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)

    def _ring(r: float, z: float) -> np.ndarray:
        return np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full(n, z)])

    outer = trimesh.convex.convex_hull(
        np.vstack([_ring(46.0, 0.0), _ring(64.0, 18.0), _ring(76.0, 52.0)])
    )
    inner = trimesh.convex.convex_hull(
        np.vstack([_ring(41.0, 6.0), _ring(58.5, 21.0), _ring(70.5, 56.0)])
    )
    return boolean_difference_watertight(outer, inner)


# ---------------------------------------------------------------------------
# Subset B: Articulated NIST Assembly Task Board Builders (mm -> SI export)
# ---------------------------------------------------------------------------


def _extrude_2d_polygon_mm(poly_xy: np.ndarray, z_min: float, z_max: float) -> trimesh.Trimesh:
    """Extrude a simple CCW 2D polygon (star-shaped around its mean) into a watertight solid."""
    pts = np.asarray(poly_xy, dtype=np.float64)
    # Ensure CCW winding via signed area
    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 < 0.0:
        pts = pts[::-1]
    n = len(pts)
    center = pts.mean(axis=0)
    verts = np.vstack(
        [
            np.column_stack([pts, np.full(n, z_min)]),
            np.column_stack([pts, np.full(n, z_max)]),
            np.array([[center[0], center[1], z_min], [center[0], center[1], z_max]]),
        ]
    )
    bc, tc = 2 * n, 2 * n + 1
    faces: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([bc, j, i])
        faces.append([tc, n + i, n + j])
    m = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    if m.volume < 0.0:
        m.invert()
    return m


def _build_spur_gear_mm(
    teeth: int,
    module_mm: float,
    face_width_mm: float,
    bore_radius_mm: float,
    phase_offset_rad: float = 0.0,
    add_knob: bool = False,
    add_index_bar: bool = False,
) -> trimesh.Trimesh:
    """Build a watertight 3D-printable involute-profile trapezoidal spur gear centered at Z in [0, face_width]."""
    r_pitch = 0.5 * module_mm * teeth
    r_add = r_pitch + 0.92 * module_mm  # slight addendum tip clearance for clean FDM meshing
    r_ded = max(bore_radius_mm + 3.0, r_pitch - 1.15 * module_mm)

    # 4 angular vertices per tooth (root_start, tip_start, tip_end, root_end)
    pitch_angle = 2.0 * math.pi / teeth
    poly: list[tuple[float, float]] = []
    for k in range(teeth):
        th0 = phase_offset_rad + k * pitch_angle
        # Tooth profile angles (symmetric about th0)
        pts_spec = [
            (r_ded, th0 - 0.34 * pitch_angle),
            (r_add, th0 - 0.16 * pitch_angle),
            (r_add, th0 + 0.16 * pitch_angle),
            (r_ded, th0 + 0.34 * pitch_angle),
        ]
        for rad, ang in pts_spec:
            poly.append((rad * math.cos(ang), rad * math.sin(ang)))

    gear_blank = _extrude_2d_polygon_mm(np.asarray(poly), 0.0, face_width_mm)

    # Raised central hub collar for axial stiffness
    hub = trimesh.creation.cylinder(radius=bore_radius_mm + 4.0, height=face_width_mm + 3.0, sections=28)
    hub.apply_translation([0.0, 0.0, 0.5 * (face_width_mm + 3.0)])
    parts = [gear_blank, hub]

    if add_knob:
        # Graspable vertical crank knob on driver gear
        knob = trimesh.creation.cylinder(radius=4.8, height=20.0, sections=20)
        knob.apply_translation([r_pitch * 0.62, 0.0, face_width_mm + 9.0])
        parts.append(knob)

    if add_index_bar:
        # Raised alignment indicator rib on driven gear
        bar = trimesh.creation.box(extents=[r_ded * 1.1, 4.0, 5.0])
        bar.apply_translation([r_ded * 0.35, 0.0, face_width_mm + 2.0])
        parts.append(bar)

    solid = boolean_union_watertight(parts)
    bore = trimesh.creation.cylinder(radius=bore_radius_mm, height=face_width_mm + 16.0, sections=28)
    bore.apply_translation([0.0, 0.0, 0.5 * face_width_mm])
    return boolean_difference_watertight(solid, bore)


def _export_nist_task(
    spec: AssemblySpec,
    printable_parts_mm: dict[str, trimesh.Trimesh],
    out_dir: Path,
    task_protocol: dict[str, Any],
) -> dict[str, Any]:
    """Write printable STLs, URDF, OpenUSD (.usda), MuJoCo MJCF (.xml), and metadata.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_dir = out_dir / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)

    stl_records: dict[str, dict[str, Any]] = {}
    for pname, mesh_mm in printable_parts_mm.items():
        if not mesh_mm.is_watertight:
            raise RuntimeError(f"Printable part '{pname}' in '{spec.name}' is not watertight.")
        p_path = stl_dir / f"{pname}_printable.stl"
        mesh_mm.export(str(p_path), file_type="stl")
        stl_records[pname] = {
            "file": f"stl/{p_path.name}",
            "triangles": int(len(mesh_mm.faces)),
            "is_watertight": bool(mesh_mm.is_watertight),
            "euler_number": int(mesh_mm.euler_number),
            "volume_mm3": float(mesh_mm.volume),
            "extents_mm": [float(x) for x in mesh_mm.extents],
        }

    sim_paths = export_all_simulation_formats(spec, out_dir=out_dir, export_usd=True, export_mujoco=True)

    active_joints = [j for j in spec.joints if j.joint_type != "fixed"]
    metadata: dict[str, Any] = {
        "schema_version": "hiveboard-articulated-asset-v1.0",
        "asset_name": spec.name,
        "articulated": True,
        "dof_count": len(active_joints),
        "hiveboard_base": asdict(spec.base_spec),
        "links": [
            {
                "name": lk.name,
                "is_virtual": lk.is_virtual,
                "mass_kg": lk.inertial.mass_kg,
                "center_of_mass_m": lk.inertial.center_of_mass_m,
                "is_positive_definite": lk.inertial.is_positive_definite,
            }
            for lk in spec.links
        ],
        "joints": [
            {
                "name": j.name,
                "type": j.joint_type,
                "parent": j.parent,
                "child": j.child,
                "axis": list(j.axis),
                "origin_xyz_m": list(j.origin_xyz_m),
                "lower": j.lower,
                "upper": j.upper,
                "damping": j.damping,
                "friction": j.friction,
                "mimic_joint": j.mimic_joint,
                "mimic_multiplier": j.mimic_multiplier if j.mimic_joint else None,
            }
            for j in spec.joints
        ],
        "printable_parts": stl_records,
        "task_protocol": task_protocol,
        "files": {
            "asset_urdf": sim_paths["urdf"].name,
            "asset_usda": sim_paths["usda"].name,
            "asset_mjcf": sim_paths["mjcf"].name,
            "metadata_json": "metadata.json",
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"spec": spec, "metadata": metadata, "printable_parts": printable_parts_mm}


def _virtual_pivot_inertia(mass_kg: float = 0.005) -> InertialProperties:
    """Create a numerically stable diagonal inertia for a massless/virtual kinematic pivot."""
    return InertialProperties(
        volume_m3=1e-6,
        volume_cm3=1.0,
        mass_kg=mass_kg,
        density_effective_kg_m3=mass_kg / 1e-6,
        center_of_mass_m=[0.0, 0.0, 0.0],
        center_of_mass_mm=[0.0, 0.0, 0.0],
        inertia_tensor_com_kg_m2=[[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]],
        ixx=1e-6, ixy=0.0, ixz=0.0, iyy=1e-6, iyz=0.0, izz=1e-6,
        principal_moments_kg_m2=[1e-6, 1e-6, 1e-6],
        principal_axes_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        is_symmetric=True,
        is_positive_definite=True,
        satisfies_triangle_inequality=True,
    )


def build_nist_spur_gear_meshing(
    out_dir: Path,
    tolerance: SocketTolerance | None = None,
) -> dict[str, Any]:
    """NIST Task 1: Coupled Spur-Gear Meshing Pair (14T + 10T, m=3.5 mm) on 2-hex cluster."""
    base_mesh, base_spec = build_cluster_base("2-hex", tolerance=tolerance, base_path=DEFAULT_BASE_PATH)
    z_deck = base_spec.top_mounting_plane_z_mm  # 19.0 mm
    cy_mid = base_spec.cluster_mount_center_xy_mm[1]  # 43.301 mm

    mod = 3.5
    z1, z2 = 14, 10
    center_dist = 0.5 * mod * (z1 + z2)  # 42.0 mm
    y1 = cy_mid - 0.5 * center_dist  # 22.301 mm
    y2 = cy_mid + 0.5 * center_dist  # 64.301 mm
    shaft_r = 5.7  # 0.3 mm radial clearance inside 6.0 mm bore
    boss_h = 3.0
    shaft_h = 20.0

    base_parts = [base_mesh]
    for sy in (y1, y2):
        boss = trimesh.creation.cylinder(radius=9.5, height=boss_h + 0.5, sections=28)
        boss.apply_translation([0.0, sy, z_deck + 0.5 * boss_h - 0.25])
        shaft = trimesh.creation.cylinder(radius=shaft_r, height=shaft_h + 0.5, sections=24)
        shaft.apply_translation([0.0, sy, z_deck + boss_h + 0.5 * shaft_h - 0.25])
        base_parts.extend([boss, shaft])
    base_solid = boolean_union_watertight(base_parts)

    # Gears seated cleanly at Z_joint = z_deck + boss_h + 0.3 mm axial play
    z_gear_seat = z_deck + boss_h + 0.3
    driver_gear = _build_spur_gear_mm(
        teeth=z1, module_mm=mod, face_width_mm=12.0, bore_radius_mm=6.0,
        phase_offset_rad=0.0, add_knob=True,
    )
    driven_gear = _build_spur_gear_mm(
        teeth=z2, module_mm=mod, face_width_mm=12.0, bore_radius_mm=6.0,
        phase_offset_rad=math.pi / z2, add_index_bar=True,
    )

    base_inert = compute_exact_inertial_properties(
        base_solid, DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL
    )
    driver_inert = compute_exact_inertial_properties(
        driver_gear, DEFAULT_PLA_DENSITY_KG_M3, 0.35, min_mass_kg=0.025
    )
    driven_inert = compute_exact_inertial_properties(
        driven_gear, DEFAULT_PLA_DENSITY_KG_M3, 0.35, min_mass_kg=0.020
    )

    base_cols = [
        CollisionPrimitive("box", (0.0, cy_mid * 1e-3, 0.5 * z_deck * 1e-3), (0, 0, 0), (0.076, 0.160, z_deck * 1e-3)),
        CollisionPrimitive("cylinder", (0.0, y1 * 1e-3, (z_deck + boss_h + 0.5 * shaft_h) * 1e-3), (0, 0, 0), (shaft_r * 1e-3, shaft_h * 1e-3)),
        CollisionPrimitive("cylinder", (0.0, y2 * 1e-3, (z_deck + boss_h + 0.5 * shaft_h) * 1e-3), (0, 0, 0), (shaft_r * 1e-3, shaft_h * 1e-3)),
    ]

    spec = AssemblySpec(
        name="nist_spur_gear_meshing",
        root_link="gear_base",
        links=[
            LinkSpec(
                name="gear_base",
                inertial=base_inert,
                visual_mesh_mm=base_solid,
                collision_primitives=base_cols,
                material_name="base_pla",
                diffuse_rgb=(0.32, 0.40, 0.50),
            ),
            LinkSpec(
                name="driver_gear_14t",
                inertial=driver_inert,
                visual_mesh_mm=driver_gear,
                collision_primitives=[
                    CollisionPrimitive("cylinder", (0.0, 0.0, 0.006), (0, 0, 0), (0.024, 0.012)),
                    CollisionPrimitive("cylinder", (0.0152, 0.0, 0.021), (0, 0, 0), (0.0048, 0.020)),
                ],
                material_name="driver_gear_pla",
                diffuse_rgb=(0.86, 0.42, 0.18),
            ),
            LinkSpec(
                name="driven_gear_10t",
                inertial=driven_inert,
                visual_mesh_mm=driven_gear,
                collision_primitives=[
                    CollisionPrimitive("cylinder", (0.0, 0.0, 0.006), (0, 0, 0), (0.017, 0.012)),
                ],
                material_name="driven_gear_pla",
                diffuse_rgb=(0.18, 0.62, 0.58),
            ),
        ],
        joints=[
            JointSpec(
                name="driver_gear_joint",
                joint_type="continuous",
                parent="gear_base",
                child="driver_gear_14t",
                origin_xyz_m=(0.0, y1 * 1e-3, z_gear_seat * 1e-3),
                axis=(0.0, 0.0, 1.0),
                effort=20.0,
                velocity=6.0,
                damping=0.015,
                friction=0.01,
            ),
            JointSpec(
                name="driven_gear_joint",
                joint_type="continuous",
                parent="gear_base",
                child="driven_gear_10t",
                origin_xyz_m=(0.0, y2 * 1e-3, z_gear_seat * 1e-3),
                axis=(0.0, 0.0, 1.0),
                effort=20.0,
                velocity=8.4,
                damping=0.015,
                friction=0.01,
                mimic_joint="driver_gear_joint",
                mimic_multiplier=-(z1 / z2),
                mimic_offset=0.0,
            ),
        ],
        base_spec=base_spec,
        articulated=True,
        fixed_base_in_sim=True,
    )

    protocol = {
        "benchmark_inspiration": "NIST Assembly Task Board #1 — Gear Meshing",
        "gear_module_mm": mod,
        "driver_teeth": z1,
        "driven_teeth": z2,
        "gear_ratio": -(z1 / z2),
        "center_distance_mm": center_dist,
        "task_goal": "Grasp driver gear crank knob and rotate >= 360 deg smoothly with coupled driven gear meshing.",
        "recommended_infill": "25% PLA (0.20 mm layer height, 4 perimeters)",
    }
    return _export_nist_task(
        spec,
        {"base": base_solid, "driver_gear_14t": driver_gear, "driven_gear_10t": driven_gear},
        out_dir,
        protocol,
    )


def build_nist_multi_peg_insertion(
    out_dir: Path,
    tolerance: SocketTolerance | None = None,
) -> dict[str, Any]:
    """NIST Task 2: Multi-Profile Peg-in-Hole Block (Round, Square, Hex pegs) on 1-hex base."""
    base_mesh, base_spec = build_cluster_base("1-hex", tolerance=tolerance, base_path=DEFAULT_BASE_PATH)
    z_top = base_spec.top_mounting_plane_z_mm  # 15.0 mm
    block_h = 26.0
    well_depth = 22.0
    well_z0 = z_top + block_h - well_depth  # 19.0 mm

    block = trimesh.creation.box(extents=[56.0, 48.0, block_h + 0.5])
    block.apply_translation([0.0, 0.0, z_top + 0.5 * block_h - 0.25])
    base_with_block = boolean_union_watertight([base_mesh, block])

    pos_round = (-16.0, 9.5)
    pos_square = (16.0, 9.5)
    pos_hex = (0.0, -11.5)

    # Carve 3 distinct precision wells (0.3 mm radial / per-side printing clearance)
    hole_round = trimesh.creation.cylinder(radius=6.3, height=well_depth + 4.0, sections=28)
    hole_round.apply_translation([pos_round[0], pos_round[1], well_z0 + 0.5 * (well_depth + 4.0)])

    hole_square = trimesh.creation.box(extents=[11.6, 11.6, well_depth + 4.0])
    hole_square.apply_translation([pos_square[0], pos_square[1], well_z0 + 0.5 * (well_depth + 4.0)])

    ang6 = np.deg2rad([0, 60, 120, 180, 240, 300])
    r_hex_hole = 6.3 / (math.sqrt(3.0) / 2.0)
    hole_hex = _extrude_2d_polygon_mm(
        np.column_stack([pos_hex[0] + r_hex_hole * np.cos(ang6), pos_hex[1] + r_hex_hole * np.sin(ang6)]),
        well_z0,
        well_z0 + well_depth + 4.0,
    )

    holes_union = boolean_union_watertight([hole_round, hole_square, hole_hex])
    base_solid = boolean_difference_watertight(base_with_block, holes_union)

    def _make_peg(shaft: trimesh.Trimesh, cap_radius: float = 8.5) -> trimesh.Trimesh:
        # Shaft sits in Z in [0, well_depth], ergonomic grip head in Z in [well_depth, well_depth + 16]
        flange = trimesh.creation.cylinder(radius=cap_radius, height=4.0, sections=24)
        flange.apply_translation([0.0, 0.0, well_depth + 1.8])
        grip = trimesh.creation.cylinder(radius=6.8, height=14.0, sections=24)
        grip.apply_translation([0.0, 0.0, well_depth + 9.5])
        return boolean_union_watertight([shaft, flange, grip])

    round_shaft = trimesh.creation.cylinder(radius=6.0, height=well_depth + 0.5, sections=28)
    round_shaft.apply_translation([0.0, 0.0, 0.5 * (well_depth + 0.5)])
    round_peg = _make_peg(round_shaft)

    square_shaft = trimesh.creation.box(extents=[11.0, 11.0, well_depth + 0.5])
    square_shaft.apply_translation([0.0, 0.0, 0.5 * (well_depth + 0.5)])
    square_peg = _make_peg(square_shaft)

    r_hex_peg = 6.0 / (math.sqrt(3.0) / 2.0)
    hex_shaft = _extrude_2d_polygon_mm(
        np.column_stack([r_hex_peg * np.cos(ang6), r_hex_peg * np.sin(ang6)]),
        0.0,
        well_depth + 0.5,
    )
    hex_peg = _make_peg(hex_shaft)

    base_inert = compute_exact_inertial_properties(
        base_solid, DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL
    )
    # Use >= 20 g per peg (matches PR #11 stability recommendation for GPU PhysX & MuJoCo grasps)
    round_inert = compute_exact_inertial_properties(round_peg, DEFAULT_PLA_DENSITY_KG_M3, 0.30, min_mass_kg=0.020)
    square_inert = compute_exact_inertial_properties(square_peg, DEFAULT_PLA_DENSITY_KG_M3, 0.30, min_mass_kg=0.020)
    hex_inert = compute_exact_inertial_properties(hex_peg, DEFAULT_PLA_DENSITY_KG_M3, 0.30, min_mass_kg=0.020)

    # Non-blocking collision primitive: solid lower base floor below wells (Z in [0, well_z0])
    base_cols = [
        CollisionPrimitive("box", (0.0, 0.0, 0.5 * well_z0 * 1e-3), (0, 0, 0), (0.076, 0.076, well_z0 * 1e-3)),
    ]

    spec = AssemblySpec(
        name="nist_multi_peg_insertion",
        root_link="peg_block_base",
        links=[
            LinkSpec(
                name="peg_block_base",
                inertial=base_inert,
                visual_mesh_mm=base_solid,
                collision_primitives=base_cols,
                material_name="base_pla",
                diffuse_rgb=(0.30, 0.38, 0.48),
            ),
            LinkSpec(
                name="round_peg",
                inertial=round_inert,
                visual_mesh_mm=round_peg,
                collision_mesh_mm=round_peg.convex_hull,
                material_name="round_peg_pla",
                diffuse_rgb=(0.84, 0.28, 0.24),
                collision_approximation="convexHull",
            ),
            LinkSpec(
                name="square_peg",
                inertial=square_inert,
                visual_mesh_mm=square_peg,
                collision_mesh_mm=square_peg.convex_hull,
                material_name="square_peg_pla",
                diffuse_rgb=(0.24, 0.64, 0.42),
                collision_approximation="convexHull",
            ),
            LinkSpec(
                name="hex_peg",
                inertial=hex_inert,
                visual_mesh_mm=hex_peg,
                collision_mesh_mm=hex_peg.convex_hull,
                material_name="hex_peg_pla",
                diffuse_rgb=(0.88, 0.66, 0.18),
                collision_approximation="convexHull",
            ),
        ],
        joints=[
            JointSpec(
                name="round_peg_joint",
                joint_type="prismatic",
                parent="peg_block_base",
                child="round_peg",
                origin_xyz_m=(pos_round[0] * 1e-3, pos_round[1] * 1e-3, (well_z0 + 0.2) * 1e-3),
                axis=(0.0, 0.0, 1.0),
                lower=0.0,
                upper=0.028,
                effort=50.0,
                velocity=0.5,
                damping=0.08,
                friction=0.05,
            ),
            JointSpec(
                name="square_peg_joint",
                joint_type="prismatic",
                parent="peg_block_base",
                child="square_peg",
                origin_xyz_m=(pos_square[0] * 1e-3, pos_square[1] * 1e-3, (well_z0 + 0.2) * 1e-3),
                axis=(0.0, 0.0, 1.0),
                lower=0.0,
                upper=0.028,
                effort=50.0,
                velocity=0.5,
                damping=0.08,
                friction=0.05,
            ),
            JointSpec(
                name="hex_peg_joint",
                joint_type="prismatic",
                parent="peg_block_base",
                child="hex_peg",
                origin_xyz_m=(pos_hex[0] * 1e-3, pos_hex[1] * 1e-3, (well_z0 + 0.2) * 1e-3),
                axis=(0.0, 0.0, 1.0),
                lower=0.0,
                upper=0.028,
                effort=50.0,
                velocity=0.5,
                damping=0.08,
                friction=0.05,
            ),
        ],
        base_spec=base_spec,
        articulated=True,
        fixed_base_in_sim=True,
    )

    protocol = {
        "benchmark_inspiration": "NIST Assembly Task Board #1 — Multi-Profile Peg-in-Hole",
        "peg_profiles": ["round_12mm", "square_11mm", "hex_12mm_ftf"],
        "radial_clearance_mm": 0.30,
        "well_depth_mm": well_depth,
        "task_goal": "Extract and re-insert all 3 profile pegs until flush seated (q = 0.000 m).",
        "recommended_infill": "25% PLA (vertical peg orientation, 0.20 mm layers)",
    }
    return _export_nist_task(
        spec,
        {"base": base_solid, "round_peg": round_peg, "square_peg": square_peg, "hex_peg": hex_peg},
        out_dir,
        protocol,
    )


def build_nist_threaded_fastener(
    out_dir: Path,
    tolerance: SocketTolerance | None = None,
) -> dict[str, Any]:
    """NIST Task 3: M16 Threaded Fastener & Captive Hex Nut (2-DOF revolute + prismatic, PR #11 style)."""
    base_mesh, base_spec = build_cluster_base("1-hex", tolerance=tolerance, base_path=DEFAULT_BASE_PATH)
    z_top = base_spec.top_mounting_plane_z_mm  # 15.0 mm
    flange_h = 5.0
    z_seat = z_top + flange_h  # 20.0 mm
    stud_h = 34.0

    flange = trimesh.creation.cylinder(radius=17.0, height=flange_h + 0.5, sections=32)
    flange.apply_translation([0.0, 0.0, z_top + 0.5 * flange_h - 0.25])

    stud_core = trimesh.creation.cylinder(radius=7.0, height=stud_h + 0.5, sections=28)
    stud_core.apply_translation([0.0, 0.0, z_seat + 0.5 * stud_h - 0.25])

    # Crisp annular ISO M16x2.0 thread ridge rings along the stud
    base_parts = [base_mesh, flange, stud_core]
    pitch = 2.0
    for k in range(1, int((stud_h - 4.0) / pitch)):
        zr = z_seat + 2.0 + k * pitch
        ring = trimesh.creation.cylinder(radius=8.0, height=0.95, sections=24)
        ring.apply_translation([0.0, 0.0, zr])
        base_parts.append(ring)

    # Chamfered lead-in nose at top of stud
    ang24 = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    tip_pts = np.vstack(
        [
            np.column_stack([7.0 * np.cos(ang24), 7.0 * np.sin(ang24), np.full(24, z_seat + stud_h - 1.0)]),
            np.column_stack([5.2 * np.cos(ang24), 5.2 * np.sin(ang24), np.full(24, z_seat + stud_h + 2.0)]),
        ]
    )
    base_parts.append(trimesh.convex.convex_hull(tip_pts))
    base_solid = boolean_union_watertight(base_parts)

    # ISO M16 Hex Nut (24 mm flat-to-flat, 14 mm thick, Ø 16.6 mm bore)
    ang6 = np.deg2rad([0, 60, 120, 180, 240, 300])
    r_nut_outer = 12.0 / (math.sqrt(3.0) / 2.0)  # 13.856 mm circumradius (24.0 mm FTF)
    nut_h = 14.0
    nut_outer = _extrude_2d_polygon_mm(
        np.column_stack([r_nut_outer * np.cos(ang6), r_nut_outer * np.sin(ang6)]),
        0.0,
        nut_h,
    )
    nut_bore = trimesh.creation.cylinder(radius=8.3, height=nut_h + 4.0, sections=28)
    nut_bore.apply_translation([0.0, 0.0, 0.5 * nut_h])
    nut_solid = boolean_difference_watertight(nut_outer, nut_bore)

    base_inert = compute_exact_inertial_properties(
        base_solid, DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL
    )
    nut_inert = compute_exact_inertial_properties(
        nut_solid, DEFAULT_PLA_DENSITY_KG_M3, 0.35, min_mass_kg=0.025
    )

    # PR #11 non-blocking primitive colliders (box base + flange cyl + stud cyl)
    base_cols = [
        CollisionPrimitive("box", (0.0, 0.0, 0.5 * z_top * 1e-3), (0, 0, 0), (0.076, 0.076, z_top * 1e-3)),
        CollisionPrimitive("cylinder", (0.0, 0.0, (z_top + 0.5 * flange_h) * 1e-3), (0, 0, 0), (0.017, flange_h * 1e-3)),
        CollisionPrimitive("cylinder", (0.0, 0.0, (z_seat + 0.5 * stud_h) * 1e-3), (0, 0, 0), (0.008, stud_h * 1e-3)),
    ]

    spec = AssemblySpec(
        name="nist_threaded_fastener",
        root_link="fastener_base",
        links=[
            LinkSpec(
                name="fastener_base",
                inertial=base_inert,
                visual_mesh_mm=base_solid,
                collision_primitives=base_cols,
                material_name="base_pla",
                diffuse_rgb=(0.34, 0.42, 0.52),
            ),
            LinkSpec(
                name="rot_pivot",
                inertial=_virtual_pivot_inertia(0.005),
                is_virtual=True,
            ),
            LinkSpec(
                name="m16_nut",
                inertial=nut_inert,
                visual_mesh_mm=nut_solid,
                collision_mesh_mm=nut_solid.convex_hull,
                material_name="m16_nut_pla",
                diffuse_rgb=(0.76, 0.56, 0.22),
                collision_approximation="convexHull",
            ),
        ],
        joints=[
            JointSpec(
                name="RevoluteJoint",
                joint_type="continuous",
                parent="fastener_base",
                child="rot_pivot",
                origin_xyz_m=(0.0, 0.0, (z_seat + 0.2) * 1e-3),
                axis=(0.0, 0.0, 1.0),
                effort=50.0,
                velocity=6.0,
                damping=0.01,
                friction=0.008,
            ),
            JointSpec(
                name="PrismaticJoint",
                joint_type="prismatic",
                parent="rot_pivot",
                child="m16_nut",
                origin_xyz_m=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
                lower=0.0,
                upper=0.022,
                effort=100.0,
                velocity=1.0,
                damping=0.05,
                friction=0.03,
            ),
        ],
        base_spec=base_spec,
        articulated=True,
        fixed_base_in_sim=True,
    )

    protocol = {
        "benchmark_inspiration": "NIST Assembly Task Board #1 — Threaded Fastener (M16x2.0)",
        "thread_nominal_diameter_mm": 16.0,
        "thread_pitch_mm": pitch,
        "nut_flat_to_flat_mm": 24.0,
        "kinematic_convention": "Continuous RevoluteJoint -> PrismaticJoint (matches HiveBoard M8/M30 PR #11)",
        "task_goal": "Thread the M16 hex nut down the stud until seated flush against the flange (PrismaticJoint = 0.0 m).",
        "recommended_infill": "25% PLA (stud vertical, nut flat)",
    }
    return _export_nist_task(
        spec,
        {"base": base_solid, "m16_nut": nut_solid},
        out_dir,
        protocol,
    )


def build_nist_sliding_connector_latch(
    out_dir: Path,
    tolerance: SocketTolerance | None = None,
) -> dict[str, Any]:
    """NIST Task 4: Shrouded Connector Insertion + Locking Bail Latch on 2-hex cluster."""
    base_mesh, base_spec = build_cluster_base("2-hex", tolerance=tolerance, base_path=DEFAULT_BASE_PATH)
    z_deck = base_spec.top_mounting_plane_z_mm  # 19.0 mm
    cy_mid = base_spec.cluster_mount_center_xy_mm[1]  # 43.301 mm

    # Shrouded receptacle shell on cell (0, 0) opening toward +Y
    shroud_outer = trimesh.creation.box(extents=[48.0, 34.0, 30.0])
    shroud_outer.apply_translation([0.0, -2.0, z_deck + 14.5])
    shroud_cavity = trimesh.creation.box(extents=[34.0, 26.0, 22.0])
    shroud_cavity.apply_translation([0.0, 4.0, z_deck + 15.0])
    shroud = boolean_difference_watertight(shroud_outer, shroud_cavity)

    # Twin linear guide rails extending toward cell (0, 1)
    rail_l = trimesh.creation.box(extents=[6.0, 88.0, 7.0])
    rail_l.apply_translation([-20.5, 58.0, z_deck + 3.25])
    rail_r = trimesh.creation.box(extents=[6.0, 88.0, 7.0])
    rail_r.apply_translation([20.5, 58.0, z_deck + 3.25])

    # Rear end-stop bar at +Y end of guide rails
    end_stop = trimesh.creation.box(extents=[47.0, 6.0, 7.0])
    end_stop.apply_translation([0.0, 102.0, z_deck + 3.25])

    # Twin pivot bosses on sides of shroud for locking bail
    pivot_y = 6.0
    pivot_z = z_deck + 22.0
    ear_l = trimesh.creation.cylinder(radius=4.5, height=4.0, sections=20)
    ear_l.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    ear_l.apply_translation([-25.5, pivot_y, pivot_z])
    ear_r = trimesh.creation.cylinder(radius=4.5, height=4.0, sections=20)
    ear_r.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    ear_r.apply_translation([25.5, pivot_y, pivot_z])

    base_solid = boolean_union_watertight([base_mesh, shroud, rail_l, rail_r, end_stop, ear_l, ear_r])

    # Moving Part 1: Sliding Connector Plug (local origin at rear mated position Y = 18.0, Z = z_deck + 4.0)
    plug_origin_y = 18.0
    plug_origin_z = z_deck + 4.5
    nose = trimesh.creation.box(extents=[31.0, 18.0, 18.0])
    nose.apply_translation([0.0, -7.0, 9.5])
    body = trimesh.creation.box(extents=[34.0, 26.0, 22.0])
    body.apply_translation([0.0, 14.0, 11.0])
    handle = trimesh.creation.box(extents=[28.0, 14.0, 30.0])
    handle.apply_translation([0.0, 31.0, 15.0])
    plug_solid = boolean_union_watertight([nose, body, handle])

    # Moving Part 2: U-Shaped Locking Bail (local origin at pivot axis (0, pivot_y, pivot_z))
    arm_len = 24.0
    arm_l = trimesh.creation.box(extents=[5.0, arm_len, 8.0])
    arm_l.apply_translation([-29.0, 0.5 * arm_len - 2.0, 0.0])
    arm_r = trimesh.creation.box(extents=[5.0, arm_len, 8.0])
    arm_r.apply_translation([29.0, 0.5 * arm_len - 2.0, 0.0])
    riser_l = trimesh.creation.box(extents=[5.0, 8.0, 16.0])
    riser_l.apply_translation([-29.0, arm_len - 4.0, 8.0])
    riser_r = trimesh.creation.box(extents=[5.0, 8.0, 16.0])
    riser_r.apply_translation([29.0, arm_len - 4.0, 8.0])
    crossbar = trimesh.creation.box(extents=[63.0, 9.0, 8.0])
    crossbar.apply_translation([0.0, arm_len - 4.0, 15.0])
    latch_solid = boolean_union_watertight([arm_l, arm_r, riser_l, riser_r, crossbar])

    base_inert = compute_exact_inertial_properties(
        base_solid, DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL
    )
    plug_inert = compute_exact_inertial_properties(
        plug_solid, DEFAULT_PLA_DENSITY_KG_M3, 0.30, min_mass_kg=0.035
    )
    latch_inert = compute_exact_inertial_properties(
        latch_solid, DEFAULT_PLA_DENSITY_KG_M3, 0.30, min_mass_kg=0.020
    )

    base_cols = [
        CollisionPrimitive("box", (0.0, cy_mid * 1e-3, 0.5 * z_deck * 1e-3), (0, 0, 0), (0.076, 0.160, z_deck * 1e-3)),
        CollisionPrimitive("box", (0.0, -0.015, (z_deck + 14.5) * 1e-3), (0, 0, 0), (0.048, 0.008, 0.030)),
        CollisionPrimitive("box", (-0.0205, 0.058, (z_deck + 3.25) * 1e-3), (0, 0, 0), (0.006, 0.088, 0.007)),
        CollisionPrimitive("box", (0.0205, 0.058, (z_deck + 3.25) * 1e-3), (0, 0, 0), (0.006, 0.088, 0.007)),
    ]

    spec = AssemblySpec(
        name="nist_sliding_connector_latch",
        root_link="connector_base",
        links=[
            LinkSpec(
                name="connector_base",
                inertial=base_inert,
                visual_mesh_mm=base_solid,
                collision_primitives=base_cols,
                material_name="base_pla",
                diffuse_rgb=(0.28, 0.36, 0.46),
            ),
            LinkSpec(
                name="connector_plug",
                inertial=plug_inert,
                visual_mesh_mm=plug_solid,
                collision_mesh_mm=plug_solid.convex_hull,
                material_name="connector_plug_pla",
                diffuse_rgb=(0.20, 0.56, 0.78),
                collision_approximation="convexHull",
            ),
            LinkSpec(
                name="latch_bail",
                inertial=latch_inert,
                visual_mesh_mm=latch_solid,
                collision_primitives=[
                    CollisionPrimitive("box", (-0.029, 0.010, 0.0), (0, 0, 0), (0.005, 0.024, 0.008)),
                    CollisionPrimitive("box", (0.029, 0.010, 0.0), (0, 0, 0), (0.005, 0.024, 0.008)),
                    CollisionPrimitive("box", (0.0, 0.020, 0.015), (0, 0, 0), (0.063, 0.009, 0.008)),
                ],
                material_name="latch_bail_pla",
                diffuse_rgb=(0.88, 0.34, 0.22),
            ),
        ],
        joints=[
            JointSpec(
                name="connector_slide_joint",
                joint_type="prismatic",
                parent="connector_base",
                child="connector_plug",
                origin_xyz_m=(0.0, plug_origin_y * 1e-3, plug_origin_z * 1e-3),
                axis=(0.0, 1.0, 0.0),
                lower=0.0,
                upper=0.044,
                effort=60.0,
                velocity=0.5,
                damping=0.10,
                friction=0.08,
            ),
            JointSpec(
                name="latch_lever_joint",
                joint_type="revolute",
                parent="connector_base",
                child="latch_bail",
                origin_xyz_m=(0.0, pivot_y * 1e-3, pivot_z * 1e-3),
                axis=(1.0, 0.0, 0.0),
                lower=0.0,
                upper=math.radians(60.0),
                effort=30.0,
                velocity=4.0,
                damping=0.02,
                friction=0.015,
            ),
        ],
        base_spec=base_spec,
        articulated=True,
        fixed_base_in_sim=True,
    )

    protocol = {
        "benchmark_inspiration": "NIST Assembly Task Board #1 — Electrical Connector + Locking Latch",
        "stages": [
            "1. Unlatch locking bail (latch_lever_joint -> 60 deg)",
            "2. Slide rectangular connector plug fully into receptacle (connector_slide_joint -> 0.0 m)",
            "3. Engage locking bail flush over plug (latch_lever_joint -> 0 deg)",
        ],
        "slide_stroke_mm": 44.0,
        "latch_throw_deg": 60.0,
        "recommended_infill": "25% PLA (base flat, plug & bail flat)",
    }
    return _export_nist_task(
        spec,
        {"base": base_solid, "connector_plug": plug_solid, "latch_bail": latch_solid},
        out_dir,
        protocol,
    )


def build_nist_rotary_valve_dial(
    out_dir: Path,
    tolerance: SocketTolerance | None = None,
) -> dict[str, Any]:
    """NIST Task 5: Calibrated Indexed Rotary Selector Dial (+-135 deg) on 1-hex base."""
    base_mesh, base_spec = build_cluster_base("1-hex", tolerance=tolerance, base_path=DEFAULT_BASE_PATH)
    z_top = base_spec.top_mounting_plane_z_mm  # 15.0 mm
    bezel_h = 8.0

    bezel = trimesh.creation.cylinder(radius=30.0, height=bezel_h + 0.5, sections=36)
    bezel.apply_translation([0.0, 0.0, z_top + 0.5 * bezel_h - 0.25])

    shaft = trimesh.creation.cylinder(radius=6.7, height=8.5, sections=24)
    shaft.apply_translation([0.0, 0.0, z_top + bezel_h + 4.0])

    base_parts = [base_mesh, bezel, shaft]
    # 7 graduated radial tick bosses at -135..+135 deg (every 45 deg)
    for deg in (-135, -90, -45, 0, 45, 90, 135):
        rad = math.radians(deg)
        tick = trimesh.creation.box(extents=[5.0, 2.4, 2.6])
        tick.apply_transform(trimesh.transformations.rotation_matrix(rad, [0, 0, 1]))
        tick.apply_translation([25.5 * math.cos(rad), 25.5 * math.sin(rad), z_top + bezel_h + 1.0])
        base_parts.append(tick)

    # Physical end-stop lug at 180 deg
    stop_lug = trimesh.creation.box(extents=[7.0, 7.0, 8.0])
    stop_lug.apply_translation([-25.0, 0.0, z_top + bezel_h + 3.8])
    base_parts.append(stop_lug)
    base_solid = boolean_union_watertight(base_parts)

    # Moving Part: Fluted T-Wing Pointer Dial (local origin at Z_seat = z_top + bezel_h + 0.4)
    z_dial_seat = z_top + bezel_h + 0.4
    drum = trimesh.creation.cylinder(radius=19.0, height=10.0, sections=32)
    drum.apply_translation([0.0, 0.0, 5.0])

    # Ergonomic vertical T-wing grip fin
    wing = trimesh.creation.box(extents=[40.0, 10.0, 22.0])
    wing.apply_translation([0.0, 0.0, 20.0])

    # Tapered front pointer arrow extending toward +X (0 deg index)
    ptr_poly = np.array([[14.0, -4.5], [27.0, 0.0], [14.0, 4.5]])
    pointer = _extrude_2d_polygon_mm(ptr_poly, 1.5, 9.0)

    dial_solid = boolean_union_watertight([drum, wing, pointer])
    bore = trimesh.creation.cylinder(radius=7.0, height=9.5, sections=24)
    bore.apply_translation([0.0, 0.0, 4.25])
    dial_solid = boolean_difference_watertight(dial_solid, bore)

    base_inert = compute_exact_inertial_properties(
        base_solid, DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL
    )
    dial_inert = compute_exact_inertial_properties(
        dial_solid, DEFAULT_PLA_DENSITY_KG_M3, 0.35, min_mass_kg=0.025
    )

    base_cols = [
        CollisionPrimitive("box", (0.0, 0.0, 0.5 * z_top * 1e-3), (0, 0, 0), (0.076, 0.076, z_top * 1e-3)),
        CollisionPrimitive("cylinder", (0.0, 0.0, (z_top + 0.5 * bezel_h) * 1e-3), (0, 0, 0), (0.030, bezel_h * 1e-3)),
    ]

    spec = AssemblySpec(
        name="nist_rotary_valve_dial",
        root_link="dial_base",
        links=[
            LinkSpec(
                name="dial_base",
                inertial=base_inert,
                visual_mesh_mm=base_solid,
                collision_primitives=base_cols,
                material_name="base_pla",
                diffuse_rgb=(0.30, 0.38, 0.48),
            ),
            LinkSpec(
                name="rotary_dial",
                inertial=dial_inert,
                visual_mesh_mm=dial_solid,
                collision_mesh_mm=dial_solid.convex_hull,
                material_name="rotary_dial_pla",
                diffuse_rgb=(0.18, 0.54, 0.66),
                collision_approximation="convexHull",
            ),
        ],
        joints=[
            JointSpec(
                name="dial_revolute_joint",
                joint_type="revolute",
                parent="dial_base",
                child="rotary_dial",
                origin_xyz_m=(0.0, 0.0, z_dial_seat * 1e-3),
                axis=(0.0, 0.0, 1.0),
                lower=-math.radians(135.0),
                upper=math.radians(135.0),
                effort=25.0,
                velocity=5.0,
                damping=0.025,
                friction=0.015,
            ),
        ],
        base_spec=base_spec,
        articulated=True,
        fixed_base_in_sim=True,
    )

    protocol = {
        "benchmark_inspiration": "NIST Assembly Task Board #2 — Calibrated Rotary Selector Dial",
        "detent_angles_deg": [-135, -90, -45, 0, 45, 90, 135],
        "limits_deg": [-135.0, 135.0],
        "task_goal": "Rotate the T-wing dial from 0 deg to commanded index angle within +-3 deg.",
        "recommended_infill": "30% PLA (torque component profile)",
    }
    return _export_nist_task(
        spec,
        {"base": base_solid, "rotary_dial": dial_solid},
        out_dir,
        protocol,
    )


# ---------------------------------------------------------------------------
# Publication-Quality Multi-View Preview Renderer
# ---------------------------------------------------------------------------


def _render_mesh_panel(
    ax: Any,
    colored_meshes: list[tuple[trimesh.Trimesh, tuple[float, float, float]]],
    title: str,
    elev: float = 26.0,
    azim: float = -48.0,
) -> None:
    """Render one or more solid Trimesh objects with Lambertian shading in a 3D subplot."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    light1 = np.array([0.45, -0.55, 0.70])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.60, 0.50, 0.40])
    light2 /= np.linalg.norm(light2)

    all_tris = []
    all_rgba = []
    bmins, bmaxs = [], []

    for mesh, rgb in colored_meshes:
        tris = mesh.triangles
        normals = mesh.face_normals
        nd1 = np.clip(normals @ light1, 0.0, 1.0)
        nd2 = np.clip(normals @ light2, 0.0, 1.0)
        inten = np.clip(0.32 + 0.56 * nd1 + 0.16 * nd2, 0.22, 1.0)
        c_rgb = np.asarray(rgb, dtype=np.float64)[None, :] * inten[:, None]
        c_rgba = np.column_stack([c_rgb, np.ones(len(tris))])
        all_tris.append(tris)
        all_rgba.append(c_rgba)
        bmins.append(mesh.bounds[0])
        bmaxs.append(mesh.bounds[1])

    cat_tris = np.concatenate(all_tris, axis=0)
    cat_rgba = np.concatenate(all_rgba, axis=0)
    poly = Poly3DCollection(
        cat_tris,
        facecolors=cat_rgba,
        edgecolors=(0.14, 0.17, 0.22, 0.06),
        linewidths=0.22,
    )
    ax.add_collection3d(poly)

    bmin = np.min(np.vstack(bmins), axis=0)
    bmax = np.max(np.vstack(bmaxs), axis=0)
    center = 0.5 * (bmin + bmax)
    half = 0.55 * float(np.max(bmax - bmin))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(max(0.0, bmin[2] - 2.0), max(0.0, bmin[2] - 2.0) + 2.0 * half)
    ax.set_box_aspect([1.0, 1.0, 1.0])
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1B263B", pad=5)
    ax.set_xlabel("X (mm)", fontsize=7.5, labelpad=1)
    ax.set_ylabel("Y (mm)", fontsize=7.5, labelpad=1)
    ax.set_zlabel("Z (mm)", fontsize=7.5, labelpad=1)
    ax.tick_params(labelsize=6.5)


def render_suite_preview(
    panels: list[dict[str, Any]],
    suptitle: str,
    out_png: Path,
    ncols: int = 3,
) -> Path:
    """Render a crisp multi-panel 3D showcase PNG for a suite of HiveBoard assets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(panels)
    nrows = math.ceil(n / ncols)
    fig = plt.figure(figsize=(5.1 * ncols, 4.6 * nrows), dpi=150, facecolor="#FFFFFF")
    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.985, color="#1B263B")

    for idx, p in enumerate(panels):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection="3d")
        _render_mesh_panel(ax, p["colored_meshes"], p["title"], elev=p.get("elev", 26.0), azim=p.get("azim", -48.0))

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# End-to-End Curated Suite Generator (Subset A + Subset B)
# ---------------------------------------------------------------------------


def generate_curated_suites(
    out_root: str | Path,
    subset: str = "all",
    render_previews: bool = True,
    tolerance: SocketTolerance | None = None,
) -> dict[str, Any]:
    """Generate both the Curated YCB Suite (6) and Articulated NIST Suite (5) + manifest."""
    out_path = Path(out_root).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    tol = tolerance or SocketTolerance()

    ycb_entries: list[dict[str, Any]] = []
    nist_entries: list[dict[str, Any]] = []

    if subset in ("all", "ycb"):
        ycb_dir = out_path / "YCB"
        ycb_specs = [
            {
                "name": "005_tomato_soup_can",
                "label": "005 Tomato Soup Can",
                "builder": build_ycb_tomato_soup_can_mm,
                "footprint": "1-hex",
                "scale_mode": "none",
                "orientation": "preserve",
                "collar": 0.0,
                "rgb": (0.76, 0.22, 0.20),
            },
            {
                "name": "025_mug",
                "label": "025 Ceramic Mug",
                "builder": build_ycb_mug_mm,
                "footprint": "1-hex",
                "scale_mode": "shrink_to_fit",
                "orientation": "pca_xy",
                "collar": 0.0,
                "rgb": (0.18, 0.48, 0.68),
            },
            {
                "name": "006_mustard_bottle",
                "label": "006 Mustard Bottle",
                "builder": build_ycb_mustard_bottle_mm,
                "footprint": "1-hex",
                "scale_mode": "none",
                "orientation": "pca_xy",
                "collar": 0.0,
                "rgb": (0.88, 0.68, 0.14),
            },
            {
                "name": "004_sugar_box",
                "label": "004 Sugar Box (1:1 Scale)",
                "builder": build_ycb_sugar_box_mm,
                "footprint": "2-hex",
                "scale_mode": "none",
                "orientation": "pca_xy",
                "collar": 0.0,
                "rgb": (0.84, 0.60, 0.24),
            },
            {
                "name": "035_power_drill",
                "label": "035 Power Drill + Collar",
                "builder": build_ycb_power_drill_mm,
                "footprint": "2-hex",
                "scale_mode": "none",
                "orientation": "preserve",
                "collar": 2.5,
                "rgb": (0.82, 0.26, 0.18),
            },
            {
                "name": "024_bowl",
                "label": "024 Wide Bowl (1:1 Scale)",
                "builder": build_ycb_bowl_mm,
                "footprint": "3-hex-triangle",
                "scale_mode": "none",
                "orientation": "preserve",
                "collar": 0.0,
                "rgb": (0.28, 0.58, 0.44),
            },
        ]

        ycb_panels: list[dict[str, Any]] = []
        for item in ycb_specs:
            name = item["name"]
            mesh_mm = item["builder"]()
            cfg = ConverterConfig(
                base_path=DEFAULT_BASE_PATH,
                footprint=item["footprint"],
                socket_tolerance=tol,
                orientation_mode=item["orientation"],
                scale_mode=item["scale_mode"],
                clearance_margin_mm=3.0,
                collar_height_mm=item["collar"],
                object_mass_kg=YCB_REFERENCE_MASS_KG[name],
                diffuse_rgb=item["rgb"],
                asset_name=name,
            )
            res = HiveBoardConverter(cfg).convert_mesh(
                mesh_mm,
                output_dir=ycb_dir / name,
                asset_name=name,
                load_info={"source_path": f"procedural_ycb:{name}", "resolved_input_units": "mm"},
            )
            meta = res.metadata
            ycb_entries.append(
                {
                    "asset_name": name,
                    "subset": "YCB",
                    "path": f"YCB/{name}",
                    "footprint": meta["hiveboard_base"]["footprint_name"],
                    "cell_count": meta["hiveboard_base"]["cell_count"],
                    "articulated": False,
                    "dof_count": 0,
                    "mass_kg": round(meta["inertial"]["mass_kg"], 4),
                    "base_pla_mass_kg": round(meta["inertial_breakdown"]["base_pla_mass_kg"], 4),
                    "watertight": meta["combined_geometry"]["is_watertight"],
                    "extents_mm": [round(x, 2) for x in meta["combined_geometry"]["extents_mm"]],
                    "formats": ["stl", "urdf", "usda", "mjcf"],
                }
            )
            if render_previews:
                comb = trimesh.load(str(res.combined_printable_stl), force="mesh")
                z_cut = meta["hiveboard_base"]["top_mounting_plane_z_mm"] + 0.05
                # Split faces visually by base vs mounted object using z threshold
                base_mask = comb.triangles_center[:, 2] <= z_cut
                obj_mask = ~base_mask
                base_sub = trimesh.Trimesh(vertices=comb.vertices, faces=comb.faces[base_mask], process=False)
                obj_sub = trimesh.Trimesh(vertices=comb.vertices, faces=comb.faces[obj_mask], process=False)
                ycb_panels.append(
                    {
                        "colored_meshes": [(base_sub, (0.34, 0.42, 0.54)), (obj_sub, item["rgb"])],
                        "title": (
                            f"{item['label']}\n"
                            f"{meta['hiveboard_base']['footprint_name']} | "
                            f"{meta['inertial']['mass_kg']*1000:.0f} g | Watertight"
                        ),
                    }
                )
        if render_previews and ycb_panels:
            render_suite_preview(
                ycb_panels,
                "HiveBoard v1.0 — Curated YCB Everyday Object Suite (1-Hex, 2-Hex & 3-Hex Bases)",
                out_path / "preview_ycb_suite.png",
                ncols=3,
            )

    if subset in ("all", "nist"):
        nist_dir = out_path / "NIST_Articulated"
        nist_builders = [
            ("nist_spur_gear_meshing", "1. Spur-Gear Meshing (14T/10T)", build_nist_spur_gear_meshing),
            ("nist_multi_peg_insertion", "2. Multi-Profile Peg Insertion", build_nist_multi_peg_insertion),
            ("nist_threaded_fastener", "3. M16 Threaded Fastener", build_nist_threaded_fastener),
            ("nist_sliding_connector_latch", "4. Sliding Connector + Latch", build_nist_sliding_connector_latch),
            ("nist_rotary_valve_dial", "5. Rotary Valve Selector Dial", build_nist_rotary_valve_dial),
        ]
        nist_panels: list[dict[str, Any]] = []
        for name, label, builder in nist_builders:
            res = builder(nist_dir / name, tolerance=tol)
            meta = res["metadata"]
            spec: AssemblySpec = res["spec"]
            total_mass = sum(lk.inertial.mass_kg for lk in spec.links if not lk.is_virtual)
            nist_entries.append(
                {
                    "asset_name": name,
                    "subset": "NIST_Articulated",
                    "path": f"NIST_Articulated/{name}",
                    "footprint": meta["hiveboard_base"]["footprint_name"],
                    "cell_count": meta["hiveboard_base"]["cell_count"],
                    "articulated": True,
                    "dof_count": meta["dof_count"],
                    "joint_types": [j["type"] for j in meta["joints"]],
                    "total_mass_kg": round(total_mass, 4),
                    "printable_part_count": len(meta["printable_parts"]),
                    "formats": ["stl", "urdf", "usda", "mjcf"],
                }
            )
            if render_previews:
                # Assemble moving parts for preview (with clean showcase offsets on pegs & latch)
                from .exporters import _compute_world_link_poses
                poses = _compute_world_link_poses(spec)
                colored = []
                for lk in spec.links:
                    if lk.visual_mesh_mm is None:
                        continue
                    m_world = lk.visual_mesh_mm.copy()
                    pos_m, R = poses[lk.name]
                    T = np.eye(4)
                    T[:3, :3] = R
                    T[:3, 3] = pos_m * 1e3
                    if name == "nist_multi_peg_insertion" and lk.name != "peg_block_base":
                        # Elevate pegs slightly in preview so round/square/hex shafts are visible
                        T[2, 3] += 13.0
                    elif name == "nist_sliding_connector_latch" and lk.name == "connector_plug":
                        T[1, 3] += 14.0
                    elif name == "nist_sliding_connector_latch" and lk.name == "latch_bail":
                        R_open = trimesh.transformations.rotation_matrix(math.radians(32.0), [1, 0, 0])[:3, :3]
                        T[:3, :3] = R @ R_open
                    m_world.apply_transform(T)
                    colored.append((m_world, lk.diffuse_rgb))
                nist_panels.append(
                    {
                        "colored_meshes": colored,
                        "title": (
                            f"{label}\n"
                            f"{meta['hiveboard_base']['footprint_name']} | "
                            f"{meta['dof_count']} DOF | {len(meta['printable_parts'])} STL parts"
                        ),
                    }
                )
        if render_previews and nist_panels:
            render_suite_preview(
                nist_panels,
                "HiveBoard v1.0 — Articulated NIST Assembly Task Board Suite (URDF + OpenUSD + MJCF)",
                out_path / "preview_nist_suite.png",
                ncols=3,
            )

    manifest = {
        "schema_version": "hiveboard-curated-suite-v1.0",
        "total_assets": len(ycb_entries) + len(nist_entries),
        "ycb_count": len(ycb_entries),
        "nist_articulated_count": len(nist_entries),
        "socket_tolerance_mm": {
            "flat_to_flat_per_side": tol.resolved_clearance_y_mm if tol.orientation == "pointy_x" else tol.resolved_clearance_x_mm,
            "point_to_point_per_side": tol.resolved_clearance_x_mm if tol.orientation == "pointy_x" else tol.resolved_clearance_y_mm,
            "orientation": tol.orientation,
        },
        "regeneration_command": "hiveboard-convert generate-suite -o Assets --subset all",
        "ycb_assets": ycb_entries,
        "nist_articulated_assets": nist_entries,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
