"""Multi-simulator exporters for HiveBoard assets: URDF, OpenUSD (.usda), and MuJoCo MJCF (.xml).

Supports both:
  1. Single-body rigid assets converted from arbitrary meshes (YCB / everyday objects).
  2. Multi-body articulated assemblies (NIST Assembly Task Board suite and custom mechanisms).

All simulation exports strictly use SI units (meters, kilograms, kg*m^2, radians in
URDF/MJCF, degrees for OpenUSD revolute limits, Z-up unless ``board_normal="+x"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal
import xml.etree.ElementTree as ET
from xml.dom import minidom

import numpy as np
import trimesh

from .base import BaseSpecification
from .inertia import InertialProperties
from .mesh_ops import write_obj_with_mtl


def sanitize_identifier(name: str) -> str:
    """Convert an arbitrary asset/link name into a valid URDF/USD/MJCF identifier."""
    safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    if not safe or safe[0].isdigit():
        safe = f"hb_{safe}"
    return safe


def rpy_to_rotation_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """Convert extrinsic XYZ (roll, pitch, yaw) radians to a 3x3 rotation matrix."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a proper 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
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
    q /= max(1e-12, float(np.linalg.norm(q)))
    if q[0] < 0.0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


@dataclass
class CollisionPrimitive:
    """Simple geometric collision primitive in SI meters (local link frame)."""

    kind: Literal["box", "cylinder", "sphere"]
    origin_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # box: (sx, sy, sz); cylinder: (radius, length); sphere: (radius,)
    params_m: tuple[float, ...] = (0.01, 0.01, 0.01)


@dataclass
class LinkSpec:
    """Definition of a rigid body link in a single-body or articulated HiveBoard assembly."""

    name: str
    inertial: InertialProperties
    visual_mesh_mm: trimesh.Trimesh | None = None
    collision_mesh_mm: trimesh.Trimesh | None = None
    collision_meshes_mm: list[trimesh.Trimesh] = field(default_factory=list)
    collision_primitives: list[CollisionPrimitive] = field(default_factory=list)
    material_name: str = "hiveboard_pla"
    diffuse_rgb: tuple[float, float, float] = (0.68, 0.72, 0.78)
    roughness: float = 0.45
    metallic: float = 0.05
    collision_approximation: Literal["convexDecomposition", "convexHull"] = "convexHull"
    is_virtual: bool = False  # e.g., intermediate rot_pivot link in 2-DOF screw joints

    def resolved_collision_meshes_mm(self) -> list[trimesh.Trimesh]:
        """Return all convex collision mesh pieces (in mm) for this link."""
        if self.collision_meshes_mm:
            return list(self.collision_meshes_mm)
        if self.collision_mesh_mm is not None:
            return [self.collision_mesh_mm]
        return []


@dataclass
class JointSpec:
    """Definition of a kinematic joint connecting parent -> child links."""

    name: str
    joint_type: Literal["fixed", "revolute", "continuous", "prismatic", "floating"]
    parent: str
    child: str
    origin_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float | None = None
    upper: float | None = None
    effort: float = 100.0
    velocity: float = 5.0
    damping: float = 0.02
    friction: float = 0.01
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0


@dataclass
class AssemblySpec:
    """Complete simulation assembly description exported to URDF, OpenUSD, and MuJoCo MJCF."""

    name: str
    root_link: str
    links: list[LinkSpec]
    joints: list[JointSpec]
    base_spec: BaseSpecification
    articulated: bool = False
    board_normal: Literal["+z", "+x"] = "+z"
    fixed_base_in_sim: bool = False
    extra_doc: str = ""


def _axis_token(axis: tuple[float, float, float]) -> str:
    """Map a canonical unit axis to OpenUSD axis token ('X', 'Y', or 'Z')."""
    ax = np.abs(np.asarray(axis, dtype=np.float64))
    idx = int(np.argmax(ax))
    return ("X", "Y", "Z")[idx]


def _write_link_meshes(
    spec: AssemblySpec,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Write SI-meter visual OBJ/MTL and multi-piece convex collision STLs under ``out_dir/meshes/``.

    Returns mapping ``link_name -> {"visual_obj": rel_path, "collision_stls": [rel_paths], ...}``.
    """
    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    files_map: dict[str, dict[str, Any]] = {}

    for link in spec.links:
        rec: dict[str, Any] = {}
        lname = sanitize_identifier(link.name)

        # Clean up any stale collision STLs from prior runs for this link
        for stale in list(meshes_dir.glob(f"{lname}_col_*.stl")) + [meshes_dir / f"{lname}_collision.stl"]:
            if stale.exists():
                stale.unlink()

        if link.visual_mesh_mm is not None:
            vis_m = link.visual_mesh_mm.copy()
            vis_m.apply_scale(1e-3)
            obj_p = meshes_dir / f"{lname}_visual.obj"
            mtl_p = meshes_dir / f"{lname}_visual.mtl"
            write_obj_with_mtl(
                vis_m,
                obj_p,
                mtl_p,
                material_name=link.material_name,
                diffuse_rgb=link.diffuse_rgb,
            )
            rec["visual_obj"] = f"meshes/{obj_p.name}"
            rec["visual_mtl"] = f"meshes/{mtl_p.name}"

        col_meshes = link.resolved_collision_meshes_mm()
        col_stls: list[str] = []
        for idx, cm in enumerate(col_meshes):
            col_m = cm.copy()
            if col_m.is_watertight and col_m.volume < 0.0:
                col_m.invert()
            col_m.apply_scale(1e-3)
            stl_p = meshes_dir / f"{lname}_col_{idx:02d}.stl"
            col_m.export(str(stl_p), file_type="stl")
            col_stls.append(f"meshes/{stl_p.name}")
        if col_stls:
            rec["collision_stls"] = col_stls
            rec["collision_stl"] = col_stls[0]

        files_map[link.name] = rec
    return files_map


# ---------------------------------------------------------------------------
# 1. URDF Exporter
# ---------------------------------------------------------------------------


def export_urdf(
    spec: AssemblySpec,
    out_dir: Path,
    mesh_files: dict[str, dict[str, Any]],
    filename: str = "asset.urdf",
) -> Path:
    """Export a clean, standards-compliant URDF matching HiveBoard conventions."""
    safe_robot = sanitize_identifier(spec.name)
    robot = ET.Element("robot", name=safe_robot)
    bs = spec.base_spec

    robot.append(
        ET.Comment(
            f" HiveBoard v1.0 URDF | Units: SI (m, kg, kg*m^2) | "
            f"Footprint: {bs.footprint_name} ({bs.cell_count} cell(s)) | "
            f"Socket clearance X/Y per side: {bs.socket_clearance_x_per_side_mm:.4f}/"
            f"{bs.socket_clearance_y_per_side_mm:.4f} mm | "
            f"Board normal: {spec.board_normal} "
        )
    )

    # Optional board_normal="+x" wrapper frame (matches PR #11 upright mounting)
    if spec.board_normal == "+x":
        ET.SubElement(robot, "link", name="World")
        j_rot = ET.SubElement(robot, "joint", name="board_normal_alignment", type="fixed")
        ET.SubElement(j_rot, "parent", link="World")
        ET.SubElement(j_rot, "child", link=sanitize_identifier(spec.root_link))
        ET.SubElement(j_rot, "origin", xyz="0 0 0", rpy="0 1.5707963268 0")

    for link in spec.links:
        lname = sanitize_identifier(link.name)
        link_el = ET.SubElement(robot, "link", name=lname)
        inert = link.inertial

        inert_el = ET.SubElement(link_el, "inertial")
        com = inert.center_of_mass_m
        ET.SubElement(
            inert_el,
            "origin",
            xyz=f"{com[0]:.8f} {com[1]:.8f} {com[2]:.8f}",
            rpy="0 0 0",
        )
        ET.SubElement(inert_el, "mass", value=f"{inert.mass_kg:.8f}")
        ET.SubElement(
            inert_el,
            "inertia",
            ixx=f"{inert.ixx:.10e}",
            ixy=f"{inert.ixy:.10e}",
            ixz=f"{inert.ixz:.10e}",
            iyy=f"{inert.iyy:.10e}",
            iyz=f"{inert.iyz:.10e}",
            izz=f"{inert.izz:.10e}",
        )

        fmap = mesh_files.get(link.name, {})
        if "visual_obj" in fmap:
            vis_el = ET.SubElement(link_el, "visual")
            ET.SubElement(vis_el, "origin", xyz="0 0 0", rpy="0 0 0")
            vis_geom = ET.SubElement(vis_el, "geometry")
            ET.SubElement(vis_geom, "mesh", filename=fmap["visual_obj"], scale="1 1 1")
            mat_el = ET.SubElement(vis_el, "material", name=f"{lname}_{link.material_name}")
            r, g, b = link.diffuse_rgb
            ET.SubElement(mat_el, "color", rgba=f"{r:.4f} {g:.4f} {b:.4f} 1.0")

        # Emit ALL convex mesh collision pieces AND ALL collision primitives
        for idx, stl_rel in enumerate(fmap.get("collision_stls", [])):
            col_el = ET.SubElement(link_el, "collision", name=f"{lname}_col_{idx:02d}")
            ET.SubElement(col_el, "origin", xyz="0 0 0", rpy="0 0 0")
            col_geom = ET.SubElement(col_el, "geometry")
            ET.SubElement(col_geom, "mesh", filename=stl_rel, scale="1 1 1")

        for idx, prim in enumerate(link.collision_primitives):
            col_el = ET.SubElement(link_el, "collision", name=f"{lname}_col_prim_{idx:02d}")
            ox, oy, oz = prim.origin_xyz_m
            rr, pp, yy = prim.origin_rpy_rad
            ET.SubElement(
                col_el,
                "origin",
                xyz=f"{ox:.6f} {oy:.6f} {oz:.6f}",
                rpy=f"{rr:.6f} {pp:.6f} {yy:.6f}",
            )
            geom_el = ET.SubElement(col_el, "geometry")
            if prim.kind == "box":
                sx, sy, sz = prim.params_m
                ET.SubElement(geom_el, "box", size=f"{sx:.6f} {sy:.6f} {sz:.6f}")
            elif prim.kind == "cylinder":
                rad, length = prim.params_m
                ET.SubElement(geom_el, "cylinder", radius=f"{rad:.6f}", length=f"{length:.6f}")
            elif prim.kind == "sphere":
                (rad,) = prim.params_m
                ET.SubElement(geom_el, "sphere", radius=f"{rad:.6f}")

    # Articulated / structural / floating joints
    for j in spec.joints:
        j_el = ET.SubElement(robot, "joint", name=sanitize_identifier(j.name), type=j.joint_type)
        ox, oy, oz = j.origin_xyz_m
        rr, pp, yy = j.origin_rpy_rad
        ET.SubElement(
            j_el,
            "origin",
            xyz=f"{ox:.8f} {oy:.8f} {oz:.8f}",
            rpy=f"{rr:.8f} {pp:.8f} {yy:.8f}",
        )
        ET.SubElement(j_el, "parent", link=sanitize_identifier(j.parent))
        ET.SubElement(j_el, "child", link=sanitize_identifier(j.child))
        if j.joint_type in ("revolute", "continuous", "prismatic"):
            ax, ay, az = j.axis
            ET.SubElement(j_el, "axis", xyz=f"{ax:.6f} {ay:.6f} {az:.6f}")
            if j.joint_type in ("revolute", "prismatic"):
                low = 0.0 if j.lower is None else j.lower
                high = 0.0 if j.upper is None else j.upper
                ET.SubElement(
                    j_el,
                    "limit",
                    lower=f"{low:.6f}",
                    upper=f"{high:.6f}",
                    effort=f"{j.effort:.4f}",
                    velocity=f"{j.velocity:.4f}",
                )
            else:
                ET.SubElement(
                    j_el,
                    "limit",
                    effort=f"{j.effort:.4f}",
                    velocity=f"{j.velocity:.4f}",
                )
            ET.SubElement(
                j_el,
                "dynamics",
                damping=f"{j.damping:.6f}",
                friction=f"{j.friction:.6f}",
            )
            if j.mimic_joint is not None:
                ET.SubElement(
                    j_el,
                    "mimic",
                    joint=sanitize_identifier(j.mimic_joint),
                    multiplier=f"{j.mimic_multiplier:.10f}",
                    offset=f"{j.mimic_offset:.10f}",
                )

    # Standardized HiveBoard socket & mount plane reference frames
    root_lname = sanitize_identifier(spec.root_link)
    ET.SubElement(robot, "link", name="hiveboard_socket_origin")
    j_sock = ET.SubElement(robot, "joint", name="hiveboard_socket_origin_joint", type="fixed")
    ET.SubElement(j_sock, "parent", link=root_lname)
    ET.SubElement(j_sock, "child", link="hiveboard_socket_origin")
    ET.SubElement(j_sock, "origin", xyz="0 0 0", rpy="0 0 0")

    mc = bs.cluster_mount_center_xy_mm
    ET.SubElement(robot, "link", name="hiveboard_mount_plane")
    j_mnt = ET.SubElement(robot, "joint", name="hiveboard_mount_plane_joint", type="fixed")
    ET.SubElement(j_mnt, "parent", link=root_lname)
    ET.SubElement(j_mnt, "child", link="hiveboard_mount_plane")
    ET.SubElement(
        j_mnt,
        "origin",
        xyz=f"{mc[0]*1e-3:.6f} {mc[1]*1e-3:.6f} {bs.top_mounting_plane_z_mm*1e-3:.6f}",
        rpy="0 0 0",
    )

    rough_bytes = ET.tostring(robot, encoding="utf-8")
    parsed = minidom.parseString(rough_bytes)
    xml_str = parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    urdf_path = out_dir / filename
    urdf_path.write_text(xml_str, encoding="utf-8")
    return urdf_path


# ---------------------------------------------------------------------------
# 2. OpenUSD / Isaac Lab (.usda) Exporter
# ---------------------------------------------------------------------------


def _format_usd_vec3_array(arr: np.ndarray, precision: int = 6) -> str:
    fmt = f"{{:.{precision}f}}"
    return "[" + ", ".join(
        f"({fmt.format(v[0])}, {fmt.format(v[1])}, {fmt.format(v[2])})" for v in arr
    ) + "]"


def _usd_mesh_block(
    prim_name: str,
    mesh_m: trimesh.Trimesh,
    indent: str,
    material_path: str | None = None,
    is_collision: bool = False,
    approximation: str = "convexDecomposition",
) -> list[str]:
    """Serialize a Trimesh (SI meters) to a valid UsdGeom.Mesh USDA block."""
    verts = np.asarray(mesh_m.vertices, dtype=np.float64)
    faces = np.asarray(mesh_m.faces, dtype=np.int64)
    vnormals = np.asarray(mesh_m.vertex_normals, dtype=np.float64)
    bmin, bmax = mesh_m.bounds

    apis: list[str] = []
    if material_path is not None and not is_collision:
        apis.append('"MaterialBindingAPI"')
    if is_collision:
        apis.extend(['"PhysicsCollisionAPI"', '"PhysicsMeshCollisionAPI"'])

    meta = ""
    if apis:
        meta = f" (\n{indent}    prepend apiSchemas = [{', '.join(apis)}]\n{indent})"

    counts = ", ".join(["3"] * len(faces))
    indices = ", ".join(str(int(i)) for i in faces.reshape(-1))
    lines = [
        f'{indent}def Mesh "{prim_name}"{meta}',
        f"{indent}{{",
        f'{indent}    float3[] extent = [({bmin[0]:.6f}, {bmin[1]:.6f}, {bmin[2]:.6f}), ({bmax[0]:.6f}, {bmax[1]:.6f}, {bmax[2]:.6f})]',
        f"{indent}    int[] faceVertexCounts = [{counts}]",
        f"{indent}    int[] faceVertexIndices = [{indices}]",
        f"{indent}    point3f[] points = {_format_usd_vec3_array(verts, 6)}",
        f"{indent}    normal3f[] normals = {_format_usd_vec3_array(vnormals, 5)} (",
        f'{indent}        interpolation = "vertex"',
        f"{indent}    )",
        f'{indent}    uniform token subdivisionScheme = "none"',
    ]
    if is_collision:
        lines.append(f'{indent}    uniform token purpose = "guide"')
        lines.append(f'{indent}    uniform token physics:approximation = "{approximation}"')
    elif material_path is not None:
        lines.append(f"{indent}    rel material:binding = <{material_path}>")
    lines.append(f"{indent}}}")
    return lines


def _usd_primitive_collider_block(
    prim_name: str,
    prim: CollisionPrimitive,
    indent: str,
) -> list[str]:
    """Serialize a CollisionPrimitive (box/cylinder/sphere) as a UsdPhysics collider prim."""
    ox, oy, oz = prim.origin_xyz_m
    qw, qx, qy, qz = rotmat_to_quat_wxyz(rpy_to_rotation_matrix(prim.origin_rpy_rad))

    if prim.kind == "box":
        sx, sy, sz = prim.params_m
        # UsdGeom.Cube has side length `size = 1.0`, scaled by (sx, sy, sz)
        return [
            f'{indent}def Cube "{prim_name}" (',
            f'{indent}    prepend apiSchemas = ["PhysicsCollisionAPI"]',
            f"{indent})",
            f"{indent}{{",
            f"{indent}    double size = 1.0",
            f'{indent}    uniform token purpose = "guide"',
            f"{indent}    double3 xformOp:translate = ({ox:.6f}, {oy:.6f}, {oz:.6f})",
            f"{indent}    quatf xformOp:orient = ({qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f})",
            f"{indent}    float3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {sz:.6f})",
            f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
            f"{indent}}}",
        ]
    if prim.kind == "cylinder":
        rad, length = prim.params_m
        return [
            f'{indent}def Cylinder "{prim_name}" (',
            f'{indent}    prepend apiSchemas = ["PhysicsCollisionAPI"]',
            f"{indent})",
            f"{indent}{{",
            f'{indent}    uniform token axis = "Z"',
            f"{indent}    double radius = {rad:.6f}",
            f"{indent}    double height = {length:.6f}",
            f'{indent}    uniform token purpose = "guide"',
            f"{indent}    double3 xformOp:translate = ({ox:.6f}, {oy:.6f}, {oz:.6f})",
            f"{indent}    quatf xformOp:orient = ({qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f})",
            f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            f"{indent}}}",
        ]
    # sphere
    (rad,) = prim.params_m
    return [
        f'{indent}def Sphere "{prim_name}" (',
        f'{indent}    prepend apiSchemas = ["PhysicsCollisionAPI"]',
        f"{indent})",
        f"{indent}{{",
        f"{indent}    double radius = {rad:.6f}",
        f'{indent}    uniform token purpose = "guide"',
        f"{indent}    double3 xformOp:translate = ({ox:.6f}, {oy:.6f}, {oz:.6f})",
        f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate"]',
        f"{indent}}}",
    ]


def _compute_world_link_poses(spec: AssemblySpec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute exact zero-configuration world poses (pos_m, R_3x3) for every link."""
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        spec.root_link: (np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
    }
    remaining = list(spec.joints)
    for _ in range(len(spec.joints) + 2):
        next_rem = []
        for j in remaining:
            if j.parent in poses:
                p_p, R_p = poses[j.parent]
                o_j = np.asarray(j.origin_xyz_m, dtype=np.float64)
                R_j = rpy_to_rotation_matrix(j.origin_rpy_rad)
                poses[j.child] = (p_p + R_p @ o_j, R_p @ R_j)
            else:
                next_rem.append(j)
        remaining = next_rem
        if not remaining:
            break
    return poses


def export_usda(
    spec: AssemblySpec,
    out_dir: Path,
    filename: str = "asset.usda",
) -> Path:
    """Export a standards-compliant OpenUSD / Isaac Lab Physics ``.usda`` stage.

    Includes:
      - ``upAxis = "Z"``, ``metersPerUnit = 1.0``, ``defaultPrim``
      - ``UsdPhysics.ArticulationRootAPI`` (for articulated assemblies)
      - ``UsdPhysics.RigidBodyAPI`` + ``UsdPhysics.MassAPI`` (exact mass, COM,
        diagonal inertia, and principal axes quaternion)
      - ``UsdPhysics.CollisionAPI`` + ``UsdPhysics.MeshCollisionAPI``
      - ``UsdPhysics.RevoluteJoint`` (limits in degrees), ``PrismaticJoint`` (limits in m),
        and ``FixedJoint`` (base anchor for articulated mechanisms)
      - ``UsdPreviewSurface`` PBR materials bound via ``MaterialBindingAPI``
      - Standardized ``hiveboard_socket_origin`` and ``hiveboard_mount_plane`` Xforms
    """
    safe_root = sanitize_identifier(spec.name)
    bs = spec.base_spec
    poses = _compute_world_link_poses(spec)

    root_apis = (
        '["PhysicsArticulationRootAPI"]'
        if spec.articulated
        else '["PhysicsRigidBodyAPI", "PhysicsMassAPI"]'
    )

    lines: list[str] = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{safe_root}"',
        "    metersPerUnit = 1.0",
        '    upAxis = "Z"',
        f'    doc = "HiveBoard v1.0 OpenUSD Physics Asset ({bs.footprint_name}, {bs.cell_count} cell(s))"',
        ")",
        "",
        f'def Xform "{safe_root}" (',
        f"    prepend apiSchemas = {root_apis}",
        ")",
        "{",
    ]

    if spec.board_normal == "+x":
        qw, qx, qy, qz = rotmat_to_quat_wxyz(rpy_to_rotation_matrix((0.0, math.pi / 2.0, 0.0)))
        lines.append(f"    quatf xformOp:orient = ({qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f})")
        lines.append('    uniform token[] xformOpOrder = ["xformOp:orient"]')

    # Looks scope with UsdPreviewSurface material per unique material name
    lines.append('    def Scope "Looks"')
    lines.append("    {")
    seen_mats: set[str] = set()
    for link in spec.links:
        if link.visual_mesh_mm is None:
            continue
        mname = sanitize_identifier(f"{link.name}_{link.material_name}")
        if mname in seen_mats:
            continue
        seen_mats.add(mname)
        r, g, b = link.diffuse_rgb
        lines.extend(
            [
                f'        def Material "{mname}"',
                "        {",
                f'            token outputs:surface.connect = </{safe_root}/Looks/{mname}/PreviewSurface.outputs:surface>',
                '            def Shader "PreviewSurface"',
                "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})",
                f"                float inputs:metallic = {link.metallic:.4f}",
                f"                float inputs:roughness = {link.roughness:.4f}",
                "                token outputs:surface",
                "            }",
                "        }",
            ]
        )
    lines.append("    }")
    lines.append("")

    if not spec.articulated:
        # Single-body rigid asset: mass/inertia directly on root Xform
        link = spec.links[0]
        inert = link.inertial
        com = inert.center_of_mass_m
        diag = inert.principal_moments_kg_m2
        q = inert.principal_axes_quat_wxyz
        lines.extend(
            [
                f"    float physics:mass = {inert.mass_kg:.8f}",
                f"    point3f physics:centerOfMass = ({com[0]:.8f}, {com[1]:.8f}, {com[2]:.8f})",
                f"    float3 physics:diagonalInertia = ({diag[0]:.10e}, {diag[1]:.10e}, {diag[2]:.10e})",
                f"    quatf physics:principalAxes = ({q[0]:.8f}, {q[1]:.8f}, {q[2]:.8f}, {q[3]:.8f})",
                "",
            ]
        )
        mname = sanitize_identifier(f"{link.name}_{link.material_name}")
        if link.visual_mesh_mm is not None:
            vis_m = link.visual_mesh_mm.copy()
            vis_m.apply_scale(1e-3)
            lines.extend(
                _usd_mesh_block(
                    "Visual",
                    vis_m,
                    indent="    ",
                    material_path=f"/{safe_root}/Looks/{mname}",
                    is_collision=False,
                )
            )
            lines.append("")
        for idx, cm in enumerate(link.resolved_collision_meshes_mm()):
            col_m = cm.copy()
            if col_m.is_watertight and col_m.volume < 0.0:
                col_m.invert()
            col_m.apply_scale(1e-3)
            lines.extend(
                _usd_mesh_block(
                    f"Collision_{idx:02d}",
                    col_m,
                    indent="    ",
                    is_collision=True,
                    approximation="convexHull",
                )
            )
            lines.append("")
        for idx, prim in enumerate(link.collision_primitives):
            lines.extend(_usd_primitive_collider_block(f"CollisionPrim_{idx:02d}", prim, indent="    "))
            lines.append("")
    else:
        # Articulated / multi-body assembly
        link_paths: dict[str, str] = {}
        for link in spec.links:
            lname = sanitize_identifier(link.name)
            link_paths[link.name] = f"/{safe_root}/{lname}"
            pos, R = poses.get(link.name, (np.zeros(3), np.eye(3)))
            qw, qx, qy, qz = rotmat_to_quat_wxyz(R)
            inert = link.inertial
            com = inert.center_of_mass_m
            diag = inert.principal_moments_kg_m2
            pq = inert.principal_axes_quat_wxyz
            lines.extend(
                [
                    f'    def Xform "{lname}" (',
                    '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
                    "    )",
                    "    {",
                    f"        double3 xformOp:translate = ({pos[0]:.8f}, {pos[1]:.8f}, {pos[2]:.8f})",
                    f"        quatf xformOp:orient = ({qw:.8f}, {qx:.8f}, {qy:.8f}, {qz:.8f})",
                    '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    f"        float physics:mass = {inert.mass_kg:.8f}",
                    f"        point3f physics:centerOfMass = ({com[0]:.8f}, {com[1]:.8f}, {com[2]:.8f})",
                    f"        float3 physics:diagonalInertia = ({diag[0]:.10e}, {diag[1]:.10e}, {diag[2]:.10e})",
                    f"        quatf physics:principalAxes = ({pq[0]:.8f}, {pq[1]:.8f}, {pq[2]:.8f}, {pq[3]:.8f})",
                ]
            )
            mname = sanitize_identifier(f"{link.name}_{link.material_name}")
            if link.visual_mesh_mm is not None:
                vis_m = link.visual_mesh_mm.copy()
                vis_m.apply_scale(1e-3)
                lines.extend(
                    _usd_mesh_block(
                        "Visual",
                        vis_m,
                        indent="        ",
                        material_path=f"/{safe_root}/Looks/{mname}",
                        is_collision=False,
                    )
                )
            for idx, cm in enumerate(link.resolved_collision_meshes_mm()):
                col_m = cm.copy()
                if col_m.is_watertight and col_m.volume < 0.0:
                    col_m.invert()
                col_m.apply_scale(1e-3)
                lines.extend(
                    _usd_mesh_block(
                        f"Collision_{idx:02d}",
                        col_m,
                        indent="        ",
                        is_collision=True,
                        approximation="convexHull",
                    )
                )
            for idx, prim in enumerate(link.collision_primitives):
                lines.extend(
                    _usd_primitive_collider_block(f"CollisionPrim_{idx:02d}", prim, indent="        ")
                )
            lines.append("    }")
            lines.append("")

        # Joints scope (floating links remain independent unconstrained RigidBodies)
        lines.append('    def Scope "Joints"')
        lines.append("    {")
        if spec.fixed_base_in_sim:
            root_path = link_paths[spec.root_link]
            lines.extend(
                [
                    '        def PhysicsFixedJoint "FixedBaseJoint"',
                    "        {",
                    f"            rel physics:body1 = <{root_path}>",
                    "            point3f physics:localPos0 = (0, 0, 0)",
                    "            point3f physics:localPos1 = (0, 0, 0)",
                    "            quatf physics:localRot0 = (1, 0, 0, 0)",
                    "            quatf physics:localRot1 = (1, 0, 0, 0)",
                    "        }",
                ]
            )
        for j in spec.joints:
            if j.joint_type == "floating":
                # Free rigid body placed at its seated world pose with NO constraining joint
                continue
            jname = sanitize_identifier(j.name)
            b0 = link_paths[j.parent]
            b1 = link_paths[j.child]
            ox, oy, oz = j.origin_xyz_m
            qw, qx, qy, qz = rotmat_to_quat_wxyz(rpy_to_rotation_matrix(j.origin_rpy_rad))
            if j.joint_type == "fixed":
                usd_type = "PhysicsFixedJoint"
                api_hdr = ""
            elif j.joint_type in ("revolute", "continuous"):
                usd_type = "PhysicsRevoluteJoint"
                api_hdr = ' (\n            prepend apiSchemas = ["PhysicsDriveAPI:angular"]\n        )'
            else:
                usd_type = "PhysicsPrismaticJoint"
                api_hdr = ' (\n            prepend apiSchemas = ["PhysicsDriveAPI:linear"]\n        )'

            lines.append(f'        def {usd_type} "{jname}"{api_hdr}')
            lines.append("        {")
            lines.append(f"            rel physics:body0 = <{b0}>")
            lines.append(f"            rel physics:body1 = <{b1}>")
            lines.append(f"            point3f physics:localPos0 = ({ox:.8f}, {oy:.8f}, {oz:.8f})")
            lines.append(f"            quatf physics:localRot0 = ({qw:.8f}, {qx:.8f}, {qy:.8f}, {qz:.8f})")
            lines.append("            point3f physics:localPos1 = (0, 0, 0)")
            lines.append("            quatf physics:localRot1 = (1, 0, 0, 0)")
            if j.joint_type in ("revolute", "continuous", "prismatic"):
                ax_tok = _axis_token(j.axis)
                lines.append(f'            uniform token physics:axis = "{ax_tok}"')
                if j.joint_type == "revolute" and j.lower is not None and j.upper is not None:
                    lines.append(f"            float physics:lowerLimit = {math.degrees(j.lower):.6f}")
                    lines.append(f"            float physics:upperLimit = {math.degrees(j.upper):.6f}")
                elif j.joint_type == "prismatic" and j.lower is not None and j.upper is not None:
                    lines.append(f"            float physics:lowerLimit = {j.lower:.6f}")
                    lines.append(f"            float physics:upperLimit = {j.upper:.6f}")
                drv_ns = "angular" if j.joint_type in ("revolute", "continuous") else "linear"
                lines.append(f'            uniform token drive:{drv_ns}:physics:type = "force"')
                lines.append(f"            float drive:{drv_ns}:physics:damping = {j.damping:.6f}")
                lines.append(f"            float drive:{drv_ns}:physics:maxForce = {j.effort:.4f}")
                if j.mimic_joint is not None:
                    lines.append(
                        f'            custom string hiveboard:mimicJoint = "{sanitize_identifier(j.mimic_joint)}"'
                    )
                    lines.append(f"            custom double hiveboard:mimicMultiplier = {j.mimic_multiplier:.10f}")
                    lines.append(f"            custom double hiveboard:mimicOffset = {j.mimic_offset:.10f}")
            lines.append("        }")
        lines.append("    }")
        lines.append("")

    # HiveBoard reference Xforms
    mc = bs.cluster_mount_center_xy_mm
    lines.extend(
        [
            '    def Xform "hiveboard_socket_origin"',
            "    {",
            "        double3 xformOp:translate = (0.0, 0.0, 0.0)",
            '        uniform token[] xformOpOrder = ["xformOp:translate"]',
            "    }",
            '    def Xform "hiveboard_mount_plane"',
            "    {",
            f"        double3 xformOp:translate = ({mc[0]*1e-3:.6f}, {mc[1]*1e-3:.6f}, {bs.top_mounting_plane_z_mm*1e-3:.6f})",
            '        uniform token[] xformOpOrder = ["xformOp:translate"]',
            "    }",
            "}",
            "",
        ]
    )

    usda_path = out_dir / filename
    usda_path.write_text("\n".join(lines), encoding="utf-8")
    return usda_path


# ---------------------------------------------------------------------------
# 3. MuJoCo MJCF (.xml) Exporter
# ---------------------------------------------------------------------------


def export_mjcf(
    spec: AssemblySpec,
    out_dir: Path,
    mesh_files: dict[str, dict[str, Any]],
    filename: str = "asset.xml",
) -> Path:
    """Export a clean, standalone MuJoCo MJCF (.xml) model validated against MuJoCo."""
    safe_model = sanitize_identifier(spec.name)
    mj = ET.Element("mujoco", model=safe_model)
    ET.SubElement(
        mj,
        "compiler",
        angle="radian",
        meshdir="meshes",
        autolimits="true",
        eulerseq="xyz",
    )
    ET.SubElement(mj, "option", timestep="0.002", gravity="0 0 -9.81", integrator="implicitfast")
    default_el = ET.SubElement(mj, "default")
    ET.SubElement(default_el, "geom", solref="0.004 1", solimp="0.95 0.99 0.001")
    ET.SubElement(default_el, "joint", solreflimit="0.004 1", solimplimit="0.95 0.99 0.001")

    asset_el = ET.SubElement(mj, "asset")
    seen_mats: set[str] = set()

    for link in spec.links:
        lname = sanitize_identifier(link.name)
        fmap = mesh_files.get(link.name, {})
        if "visual_obj" in fmap:
            ET.SubElement(
                asset_el,
                "mesh",
                name=f"{lname}_vis_mesh",
                file=Path(fmap["visual_obj"]).name,
                scale="1 1 1",
            )
        for idx, stl_rel in enumerate(fmap.get("collision_stls", [])):
            ET.SubElement(
                asset_el,
                "mesh",
                name=f"{lname}_col_mesh_{idx:02d}",
                file=Path(stl_rel).name,
                scale="1 1 1",
            )
        mname = f"{lname}_{link.material_name}"
        if mname not in seen_mats:
            seen_mats.add(mname)
            r, g, b = link.diffuse_rgb
            ET.SubElement(
                asset_el,
                "material",
                name=mname,
                rgba=f"{r:.4f} {g:.4f} {b:.4f} 1.0",
                specular="0.25",
                shininess="0.3",
            )

    worldbody = ET.SubElement(mj, "worldbody")
    link_map = {lk.name: lk for lk in spec.links}
    poses = _compute_world_link_poses(spec)
    R_board = (
        rpy_to_rotation_matrix((0.0, math.pi / 2.0, 0.0))
        if spec.board_normal == "+x"
        else np.eye(3, dtype=np.float64)
    )
    children_by_parent: dict[str, list[JointSpec]] = {lk.name: [] for lk in spec.links}
    for j in spec.joints:
        children_by_parent.setdefault(j.parent, []).append(j)

    def _add_body(
        parent_el: ET.Element,
        link_name: str,
        incoming_joint: JointSpec | None,
        is_root: bool,
        is_floating_child: bool = False,
    ) -> None:
        lk = link_map[link_name]
        lname = sanitize_identifier(lk.name)
        body_attrib: dict[str, str] = {"name": lname}
        if is_floating_child:
            p_w, R_w = poses.get(link_name, (np.zeros(3), np.eye(3)))
            p_w = R_board @ p_w
            R_w = R_board @ R_w
            body_attrib["pos"] = f"{p_w[0]:.8f} {p_w[1]:.8f} {p_w[2]:.8f}"
            qw, qx, qy, qz = rotmat_to_quat_wxyz(R_w)
            if abs(qw - 1.0) > 1e-9 or abs(qx) > 1e-9 or abs(qy) > 1e-9 or abs(qz) > 1e-9:
                body_attrib["quat"] = f"{qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f}"
        elif incoming_joint is not None:
            ox, oy, oz = incoming_joint.origin_xyz_m
            rr, pp, yy = incoming_joint.origin_rpy_rad
            body_attrib["pos"] = f"{ox:.8f} {oy:.8f} {oz:.8f}"
            if any(abs(v) > 1e-9 for v in (rr, pp, yy)):
                qw, qx, qy, qz = rotmat_to_quat_wxyz(rpy_to_rotation_matrix((rr, pp, yy)))
                body_attrib["quat"] = f"{qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f}"
        elif is_root and spec.board_normal == "+x":
            qw, qx, qy, qz = rotmat_to_quat_wxyz(R_board)
            body_attrib["quat"] = f"{qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f}"

        body_el = ET.SubElement(parent_el, "body", **body_attrib)

        if (is_root and not spec.fixed_base_in_sim) or is_floating_child:
            ET.SubElement(body_el, "freejoint", name=f"{lname}_freejoint")

        if incoming_joint is not None and incoming_joint.joint_type not in ("fixed", "floating"):
            j = incoming_joint
            j_attrib: dict[str, str] = {
                "name": sanitize_identifier(j.name),
                "type": "hinge" if j.joint_type in ("revolute", "continuous") else "slide",
                "axis": f"{j.axis[0]:.6f} {j.axis[1]:.6f} {j.axis[2]:.6f}",
                "damping": f"{j.damping:.6f}",
                "frictionloss": f"{j.friction:.6f}",
            }
            if j.joint_type in ("revolute", "prismatic") and j.lower is not None and j.upper is not None:
                j_attrib["limited"] = "true"
                j_attrib["range"] = f"{j.lower:.6f} {j.upper:.6f}"
            else:
                j_attrib["limited"] = "false"
            ET.SubElement(body_el, "joint", **j_attrib)

        inert = lk.inertial
        com = inert.center_of_mass_m
        # IMPORTANT: MuJoCo fullinertia order is (Ixx, Iyy, Izz, Ixy, Ixz, Iyz)
        ET.SubElement(
            body_el,
            "inertial",
            pos=f"{com[0]:.8f} {com[1]:.8f} {com[2]:.8f}",
            mass=f"{inert.mass_kg:.8f}",
            fullinertia=(
                f"{inert.ixx:.10e} {inert.iyy:.10e} {inert.izz:.10e} "
                f"{inert.ixy:.10e} {inert.ixz:.10e} {inert.iyz:.10e}"
            ),
        )

        fmap = mesh_files.get(lk.name, {})
        mname = f"{lname}_{lk.material_name}"
        if "visual_obj" in fmap:
            ET.SubElement(
                body_el,
                "geom",
                name=f"{lname}_visual",
                type="mesh",
                mesh=f"{lname}_vis_mesh",
                material=mname,
                contype="0",
                conaffinity="0",
                group="1",
            )

        # Emit ALL convex mesh collision pieces AND ALL primitive colliders
        for idx in range(len(fmap.get("collision_stls", []))):
            ET.SubElement(
                body_el,
                "geom",
                name=f"{lname}_col_{idx:02d}",
                type="mesh",
                mesh=f"{lname}_col_mesh_{idx:02d}",
                contype="1",
                conaffinity="1",
                group="3",
                rgba="0.2 0.7 0.2 0.35",
            )

        for idx, prim in enumerate(lk.collision_primitives):
            ox, oy, oz = prim.origin_xyz_m
            g_attr: dict[str, str] = {
                "name": f"{lname}_col_prim_{idx:02d}",
                "pos": f"{ox:.6f} {oy:.6f} {oz:.6f}",
                "contype": "1",
                "conaffinity": "1",
                "group": "3",
                "rgba": "0.2 0.7 0.2 0.35",
            }
            if any(abs(v) > 1e-9 for v in prim.origin_rpy_rad):
                qw, qx, qy, qz = rotmat_to_quat_wxyz(rpy_to_rotation_matrix(prim.origin_rpy_rad))
                g_attr["quat"] = f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}"
            if prim.kind == "box":
                sx, sy, sz = prim.params_m
                g_attr["type"] = "box"
                g_attr["size"] = f"{sx*0.5:.6f} {sy*0.5:.6f} {sz*0.5:.6f}"
            elif prim.kind == "cylinder":
                rad, length = prim.params_m
                g_attr["type"] = "cylinder"
                g_attr["size"] = f"{rad:.6f} {length*0.5:.6f}"
            elif prim.kind == "sphere":
                (rad,) = prim.params_m
                g_attr["type"] = "sphere"
                g_attr["size"] = f"{rad:.6f}"
            ET.SubElement(body_el, "geom", **g_attr)

        if is_root:
            bs = spec.base_spec
            mc = bs.cluster_mount_center_xy_mm
            ET.SubElement(body_el, "site", name="hiveboard_socket_origin", pos="0 0 0", size="0.003")
            ET.SubElement(
                body_el,
                "site",
                name="hiveboard_mount_plane",
                pos=f"{mc[0]*1e-3:.6f} {mc[1]*1e-3:.6f} {bs.top_mounting_plane_z_mm*1e-3:.6f}",
                size="0.003",
            )

        for cj in children_by_parent.get(link_name, []):
            if cj.joint_type == "floating":
                # Free-body child must be placed directly under <worldbody> with <freejoint>
                _add_body(worldbody, cj.child, incoming_joint=cj, is_root=False, is_floating_child=True)
            else:
                _add_body(body_el, cj.child, incoming_joint=cj, is_root=False, is_floating_child=False)

    _add_body(worldbody, spec.root_link, incoming_joint=None, is_root=True)

    # Contact exclusions between directly jointed parent-child pairs (NEVER exclude floating bodies!)
    constrained_joints = [j for j in spec.joints if j.joint_type != "floating"]
    if constrained_joints:
        seen_pairs: set[tuple[str, str]] = set()
        exclude_pairs: list[tuple[str, str]] = []
        for j in constrained_joints:
            p_id, c_id = sanitize_identifier(j.parent), sanitize_identifier(j.child)
            pair = (min(p_id, c_id), max(p_id, c_id))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                exclude_pairs.append(pair)
            # Also exclude grandparent -> child (for 2-DOF screw joints via rot_pivot)
            for j2 in constrained_joints:
                if j2.child == j.parent:
                    gp_id = sanitize_identifier(j2.parent)
                    gp_pair = (min(gp_id, c_id), max(gp_id, c_id))
                    if gp_pair not in seen_pairs:
                        seen_pairs.add(gp_pair)
                        exclude_pairs.append(gp_pair)
            # Also exclude coupled mimic sibling bodies (e.g., meshing spur gears driven by equality)
            if j.mimic_joint is not None:
                for j2 in constrained_joints:
                    if j2.name == j.mimic_joint:
                        sib_id = sanitize_identifier(j2.child)
                        sib_pair = (min(sib_id, c_id), max(sib_id, c_id))
                        if sib_pair not in seen_pairs:
                            seen_pairs.add(sib_pair)
                            exclude_pairs.append(sib_pair)
        if exclude_pairs:
            contact_el = ET.SubElement(mj, "contact")
            for b1, b2 in exclude_pairs:
                ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

    # Mimic / coupled joint equality constraints (e.g., meshing spur gears, M16 threaded screw).
    # Note: MuJoCo scales equality constraint regularization by diagApprox = invweight(j1) + invweight(j2)
    # without weighting by polycoef[1]^2. Whenever 0 < |multiplier| < 1 (e.g. screw lead 0.000318 m/rad),
    # emit the mathematically identical inverted equation q_master = (-off/m) + (1/m) * q_slave so |a1| >= 1,
    # keeping constraint stiffness exact without compliance drift.
    mimic_joints = [j for j in constrained_joints if j.mimic_joint is not None]
    if mimic_joints:
        eq_el = ET.SubElement(mj, "equality")
        for j in mimic_joints:
            j_slave = sanitize_identifier(j.name)
            j_master = sanitize_identifier(j.mimic_joint)  # type: ignore[arg-type]
            m_val = float(j.mimic_multiplier)
            off_val = float(j.mimic_offset)
            if 0.0 < abs(m_val) < 1.0:
                j1_name, j2_name = j_master, j_slave
                a1 = 1.0 / m_val
                a0 = -off_val / m_val
            else:
                j1_name, j2_name = j_slave, j_master
                a1 = m_val
                a0 = off_val
            ET.SubElement(
                eq_el,
                "joint",
                joint1=j1_name,
                joint2=j2_name,
                polycoef=f"{a0:.10f} {a1:.10f} 0 0 0",
                solref="0.004 1",
                solimp="0.99 0.999 0.0001",
            )

    rough_bytes = ET.tostring(mj, encoding="utf-8")
    parsed = minidom.parseString(rough_bytes)
    xml_str = parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    mjcf_path = out_dir / filename
    mjcf_path.write_text(xml_str, encoding="utf-8")
    return mjcf_path


def export_all_simulation_formats(
    spec: AssemblySpec,
    out_dir: Path,
    export_usd: bool = True,
    export_mujoco: bool = True,
) -> dict[str, Path]:
    """Export meshes + URDF + optional OpenUSD (.usda) + optional MuJoCo MJCF (.xml)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_files = _write_link_meshes(spec, out_dir)
    outputs: dict[str, Path] = {}
    outputs["urdf"] = export_urdf(spec, out_dir, mesh_files)
    if export_usd:
        outputs["usda"] = export_usda(spec, out_dir)
    if export_mujoco:
        outputs["mjcf"] = export_mjcf(spec, out_dir, mesh_files)
    return outputs
