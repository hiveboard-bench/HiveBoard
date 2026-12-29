"""Comprehensive verification suite for HiveBoard Universal 3D Asset Converter (v1.0).

Covers:
  1. Exact asymmetric XY socket fit tolerance (0.153 mm flat / 0.1765 mm point per side,
     both pointy_x and pointy_y orientations, plus explicit custom XY overrides).
  2. Standard PLA infill mass (25-35 g single-cell base), exact analytical tetrahedral
     inertia vs closed-form hex-prism equations, two-material Parallel-Axis composition,
     and OpenUSD principal-axis quaternion reconstruction.
  3. Multi-cell cluster bases (1-hex, 2-hex, 2-hex-diag, 3-hex-triangle, 3-hex-linear,
     custom axial coordinates, auto-selection) including exact zero-interference CSG
     verification against the repository's real ``STL/Honeycomb/Honeycomb_Panel.stl``.
  4. End-to-end conversion, chamfered collar, ``board_normal="+x"``, ``batch-ycb`` CLI,
     and ``generate-suite`` CLI smoke tests.
  5. Full validation of all 11 curated assets in ``Assets/`` (6 YCB + 5 Articulated NIST)
     across printable STL, URDF, OpenUSD (``pxr.Usd``), and MuJoCo MJCF (``mujoco`` 200-step
     physics rollout & coupled spur-gear ratio verification).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from hiveboard_converter import (
    ConverterConfig,
    DEFAULT_BASE_PATH,
    DEFAULT_PLA_DENSITY_KG_M3,
    DEFAULT_PLA_EFFECTIVE_INFILL,
    DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM,
    DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM,
    HONEYCOMB_CELL_PITCH_MM,
    HONEYCOMB_FLOOR_HEIGHT_MM,
    HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM,
    HONEYCOMB_SOCKET_POINT_TO_POINT_MM,
    HiveBoardConverter,
    OFFICIAL_BASE_HEIGHT_MM,
    OFFICIAL_HEX_CIRCUMRADIUS_MM,
    OFFICIAL_HEX_FLAT_TO_FLAT_MM,
    OFFICIAL_HEX_INRADIUS_MM,
    OFFICIAL_HEX_POINT_TO_POINT_MM,
    SocketTolerance,
    batch_convert_ycb_directory,
    boolean_intersection_volume,
    build_cluster_base,
    combine_inertial_properties,
    compute_exact_inertial_properties,
    load_hiveboard_base,
    parse_cells,
    select_auto_footprint,
)
from hiveboard_converter.suites import (
    build_ycb_bowl_mm,
    build_ycb_mug_mm,
    build_ycb_sugar_box_mm,
    build_ycb_tomato_soup_can_mm,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
HONEYCOMB_PANEL_STL = REPO_ROOT / "STL" / "Honeycomb" / "Honeycomb_Panel.stl"
ASSETS_ROOT = REPO_ROOT / "Assets"

try:
    from pxr import Usd, UsdGeom, UsdPhysics

    HAS_USD = True
except ImportError:
    HAS_USD = False

try:
    import mujoco

    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


# ---------------------------------------------------------------------------
# 1. Exact Asymmetric XY Socket Fit Tolerance & Base Specification
# ---------------------------------------------------------------------------


def test_default_socket_tolerance_matches_official_base_and_honeycomb() -> None:
    mesh, spec = load_hiveboard_base(DEFAULT_BASE_PATH)

    assert spec.is_watertight is True
    assert spec.is_winding_consistent is True
    assert spec.vertex_count == 12
    assert spec.edge_count == 30
    assert spec.triangle_count == 20
    assert spec.euler_characteristic == 2
    assert mesh.volume > 0.0

    # Exact Honeycomb_Panel socket cavity minus asymmetric clearances:
    #   pointy_x: X is point-to-point (0.1765/side = 0.353 total), Y is flat-to-flat (0.153/side = 0.306 total)
    assert math.isclose(spec.socket_clearance_x_per_side_mm, 0.1765, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_x_total_mm, 0.353, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_y_per_side_mm, 0.153, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_y_total_mm, 0.306, abs_tol=1e-6)

    assert math.isclose(spec.plug_span_x_mm, OFFICIAL_HEX_POINT_TO_POINT_MM, abs_tol=1e-3)
    assert math.isclose(spec.plug_span_y_mm, OFFICIAL_HEX_FLAT_TO_FLAT_MM, abs_tol=1e-3)
    assert math.isclose(spec.height_z_mm, OFFICIAL_BASE_HEIGHT_MM, abs_tol=1e-4)
    assert math.isclose(spec.honeycomb_pitch_mm, HONEYCOMB_CELL_PITCH_MM, abs_tol=1e-4)


def test_pointy_y_exact_0153_x_and_01765_y_clearance() -> None:
    tol = SocketTolerance(orientation="pointy_y")
    mesh, spec = build_cluster_base("1-hex", tolerance=tol)

    assert mesh.is_watertight is True
    assert math.isclose(spec.socket_clearance_x_per_side_mm, 0.153, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_x_total_mm, 0.306, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_y_per_side_mm, 0.1765, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_y_total_mm, 0.353, abs_tol=1e-6)

    assert math.isclose(
        float(mesh.extents[0]),
        HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM - 0.306,
        abs_tol=1e-3,
    )
    assert math.isclose(
        float(mesh.extents[1]),
        HONEYCOMB_SOCKET_POINT_TO_POINT_MM - 0.353,
        abs_tol=1e-3,
    )


def test_explicit_custom_asymmetric_xy_socket_clearance() -> None:
    tol = SocketTolerance(clearance_x_mm=0.153, clearance_y_mm=0.1765, orientation="pointy_x")
    mesh, spec = build_cluster_base("1-hex", tolerance=tol)

    assert math.isclose(spec.socket_clearance_x_per_side_mm, 0.153, abs_tol=1e-6)
    assert math.isclose(spec.socket_clearance_y_per_side_mm, 0.1765, abs_tol=1e-6)
    assert math.isclose(float(mesh.extents[0]), HONEYCOMB_SOCKET_POINT_TO_POINT_MM - 0.306, abs_tol=1e-3)
    assert math.isclose(float(mesh.extents[1]), HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM - 0.353, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# 2. PLA Infill Mass, Analytical Tetrahedral Inertia & Two-Material Composition
# ---------------------------------------------------------------------------


def test_pla_infill_base_mass_and_exact_hex_prism_inertia() -> None:
    mesh, spec = load_hiveboard_base(DEFAULT_BASE_PATH)
    inert = compute_exact_inertial_properties(
        mesh,
        density_kg_m3=DEFAULT_PLA_DENSITY_KG_M3,
        infill_factor=DEFAULT_PLA_EFFECTIVE_INFILL,
    )

    # Realistic single-cell PLA printed base mass (~25-35 g)
    assert 0.025 <= inert.mass_kg <= 0.035

    R_m = spec.circumradius_mm * 1e-3
    h_m = spec.height_z_mm * 1e-3
    expected_izz = (5.0 / 12.0) * inert.mass_kg * (R_m**2)
    expected_ixx = inert.mass_kg * ((5.0 / 24.0) * (R_m**2) + (1.0 / 12.0) * (h_m**2))

    assert math.isclose(inert.izz, expected_izz, rel_tol=1e-4)
    assert math.isclose(inert.ixx, expected_ixx, rel_tol=1e-4)
    assert math.isclose(inert.iyy, expected_ixx, rel_tol=1e-4)
    assert inert.is_symmetric is True
    assert inert.is_positive_definite is True
    assert inert.satisfies_triangle_inequality is True


def test_two_material_parallel_axis_composition_and_principal_quat() -> None:
    base_mesh, _ = load_hiveboard_base(DEFAULT_BASE_PATH)
    can_mesh = build_ycb_tomato_soup_can_mm()
    can_mesh.apply_translation([0.0, 0.0, 15.0])

    i_base = compute_exact_inertial_properties(base_mesh, DEFAULT_PLA_DENSITY_KG_M3, DEFAULT_PLA_EFFECTIVE_INFILL)
    i_obj = compute_exact_inertial_properties(can_mesh, target_mass_kg=0.349)
    i_tot = combine_inertial_properties([i_base, i_obj])

    assert math.isclose(i_tot.mass_kg, i_base.mass_kg + i_obj.mass_kg, rel_tol=1e-9)
    expected_com_z = (
        i_base.mass_kg * i_base.center_of_mass_m[2] + i_obj.mass_kg * i_obj.center_of_mass_m[2]
    ) / i_tot.mass_kg
    assert math.isclose(i_tot.center_of_mass_m[2], expected_com_z, rel_tol=1e-8)
    assert i_tot.is_symmetric and i_tot.is_positive_definite and i_tot.satisfies_triangle_inequality

    # Verify principal-axes quaternion reconstructs full 3x3 inertia tensor exactly
    w, x, y, z = i_tot.principal_axes_quat_wxyz
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    reconstructed = R @ np.diag(i_tot.principal_moments_kg_m2) @ R.T
    assert np.allclose(reconstructed, np.asarray(i_tot.inertia_tensor_com_kg_m2), atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Multi-Cell Clusters, Manifoldness & Zero Honeycomb Interference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "footprint,expected_cells",
    [
        ("1-hex", 1),
        ("2-hex", 2),
        ("2-hex-diag", 2),
        ("3-hex-triangle", 3),
        ("3-hex-linear", 3),
        ("0,0;1,0;1,-1", 3),
    ],
)
def test_multicell_bases_watertight_manifold_and_euler(footprint: str, expected_cells: int) -> None:
    mesh, spec = build_cluster_base(footprint=footprint)

    assert spec.cell_count == expected_cells
    assert mesh.is_watertight is True
    assert mesh.is_winding_consistent is True
    assert mesh.volume > 0.0
    assert mesh.euler_number == 2
    assert len(mesh.split(only_watertight=False)) == 1
    assert math.isclose(float(mesh.bounds[0, 2]), 0.0, abs_tol=1e-4)
    if expected_cells == 1:
        assert math.isclose(float(mesh.bounds[1, 2]), 15.0, abs_tol=1e-4)
    else:
        assert math.isclose(float(mesh.bounds[1, 2]), 19.0, abs_tol=1e-4)


def test_disconnected_multicell_raises() -> None:
    with pytest.raises(ValueError, match="disconnected"):
        parse_cells("0,0;2,0")


@pytest.mark.skipif(not HONEYCOMB_PANEL_STL.exists(), reason="Official Honeycomb_Panel.stl not present")
@pytest.mark.parametrize("preset", ["1-hex", "2-hex", "2-hex-diag", "3-hex-triangle", "3-hex-linear"])
def test_multicell_zero_interference_with_real_honeycomb_panel(preset: str) -> None:
    """Exact CSG proof that 1-hex, 2-hex, and 3-hex bases seat into Honeycomb_Panel.stl with zero overlap."""
    hc = trimesh.load(str(HONEYCOMB_PANEL_STL), force="mesh")
    hc.apply_translation([0.0, 0.0, -HONEYCOMB_FLOOR_HEIGHT_MM])

    base, _ = build_cluster_base(preset, tolerance=SocketTolerance())
    # Lift by 0.01 mm to separate exact coplanar Z=0 floor / Z=15 rim contact faces
    base_lifted = base.copy()
    base_lifted.apply_translation([0.0, 0.0, 0.01])

    inter_vol = boolean_intersection_volume(base_lifted, hc)
    assert inter_vol < 1e-5, f"Expected 0 intersection volume for {preset}, got {inter_vol}"


def test_auto_footprint_selection() -> None:
    can = build_ycb_tomato_soup_can_mm()
    sugar = build_ycb_sugar_box_mm()
    bowl = build_ycb_bowl_mm()

    assert select_auto_footprint(can) == "1-hex"
    assert select_auto_footprint(sugar) == "2-hex"
    assert select_auto_footprint(bowl) == "3-hex-triangle"


# ---------------------------------------------------------------------------
# 4. End-to-End Converter, board_normal="+x", batch-ycb, and CLI
# ---------------------------------------------------------------------------


def test_end_to_end_converter_multicell_collar_and_board_normal_x(tmp_path: Path) -> None:
    mug = build_ycb_mug_mm()
    in_path = tmp_path / "mug_meters.obj"
    mug_m = mug.copy()
    mug_m.apply_scale(1e-3)
    mug_m.export(str(in_path))

    out_dir = tmp_path / "out_mug"
    cfg = ConverterConfig(
        footprint="1-hex",
        input_units="auto",
        orientation_mode="pca_xy",
        collar_height_mm=2.0,
        object_mass_kg=0.118,
        board_normal="+x",
        asset_name="test_mug",
    )
    res = HiveBoardConverter(cfg).convert(in_path, out_dir)

    for p in (
        res.combined_printable_stl,
        res.asset_visual_obj,
        res.asset_collision_stl,
        res.asset_urdf,
        res.asset_usda,
        res.asset_mjcf,
        res.metadata_json,
    ):
        assert p is not None and p.exists() and p.stat().st_size > 0

    # Check board_normal="+x" World link wrapper in URDF
    root = ET.parse(res.asset_urdf).getroot()
    link_names = {el.attrib["name"] for el in root.findall("link")}
    assert {"World", "test_mug_link", "hiveboard_socket_origin", "hiveboard_mount_plane"} <= link_names

    # Check two-material mass = base PLA (~28-30 g + collar) + 118 g mug
    assert 0.140 <= res.metadata["inertial"]["mass_kg"] <= 0.165


def test_batch_ycb_and_cli_smoke(tmp_path: Path) -> None:
    ycb_in = tmp_path / "mock_ycb"
    (ycb_in / "005_tomato_soup_can" / "google_16k").mkdir(parents=True)
    (ycb_in / "004_sugar_box" / "tsdf").mkdir(parents=True)

    build_ycb_tomato_soup_can_mm().export(str(ycb_in / "005_tomato_soup_can" / "google_16k" / "textured.obj"))
    build_ycb_sugar_box_mm().export(str(ycb_in / "004_sugar_box" / "tsdf" / "nontextured.stl"), file_type="stl")

    out_batch = tmp_path / "batch_out"
    manifest = batch_convert_ycb_directory(ycb_in, out_batch, footprint="auto", scale_mode="none")
    assert manifest["asset_count"] == 2
    by_name = {a["asset_name"]: a for a in manifest["assets"]}
    assert by_name["005_tomato_soup_can"]["footprint"] == "1-hex"
    assert by_name["004_sugar_box"]["footprint"] == "2-hex"

    # CLI inspect-base smoke test
    proc = subprocess.run(
        [sys.executable, "-m", "hiveboard_converter.cli", "inspect-base"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert math.isclose(parsed["plug_span_x_mm"], OFFICIAL_HEX_POINT_TO_POINT_MM, abs_tol=1e-2)


# ---------------------------------------------------------------------------
# 5. Complete Curated Suite Verification (All 6 YCB + 5 Articulated NIST)
# ---------------------------------------------------------------------------


def _curated_asset_dirs() -> list[Path]:
    if not ASSETS_ROOT.exists():
        return []
    dirs: list[Path] = []
    for sub in ("YCB", "NIST_Articulated"):
        p = ASSETS_ROOT / sub
        if p.exists():
            dirs.extend(sorted(d for d in p.iterdir() if d.is_dir()))
    return dirs


@pytest.mark.skipif(not (ASSETS_ROOT / "manifest.json").exists(), reason="Curated Assets/ not generated")
def test_curated_manifest_counts() -> None:
    manifest = json.loads((ASSETS_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ycb_count"] == 6
    assert manifest["nist_articulated_count"] == 5
    assert manifest["total_assets"] == 11
    assert (ASSETS_ROOT / "preview_ycb_suite.png").exists()
    assert (ASSETS_ROOT / "preview_nist_suite.png").exists()


@pytest.mark.parametrize("asset_dir", _curated_asset_dirs(), ids=lambda p: p.name)
def test_curated_asset_stl_and_urdf(asset_dir: Path) -> None:
    meta = json.loads((asset_dir / "metadata.json").read_text(encoding="utf-8"))

    # 1. All printable STLs watertight & positive volume
    if meta["articulated"]:
        stl_files = sorted((asset_dir / "stl").glob("*_printable.stl"))
        assert len(stl_files) >= 2
    else:
        stl_files = [asset_dir / "combined_printable.stl"]

    for stl_p in stl_files:
        m = trimesh.load(str(stl_p), force="mesh")
        assert m.is_watertight is True, f"{stl_p} not watertight"
        assert m.is_winding_consistent is True
        assert m.volume > 0.0

    # 2. URDF XML schema, relative meshes, frames & positive-definite inertias
    urdf_p = asset_dir / "asset.urdf"
    root = ET.parse(urdf_p).getroot()
    assert root.tag == "robot"
    links = {el.attrib["name"]: el for el in root.findall("link")}
    assert "hiveboard_socket_origin" in links
    assert "hiveboard_mount_plane" in links

    for lname, el in links.items():
        if lname in {"hiveboard_socket_origin", "hiveboard_mount_plane"}:
            continue
        mass_el = el.find("inertial/mass")
        assert mass_el is not None and float(mass_el.attrib["value"]) > 0.0
        ie = el.find("inertial/inertia")
        assert ie is not None
        I = np.array(
            [
                [float(ie.attrib["ixx"]), float(ie.attrib["ixy"]), float(ie.attrib["ixz"])],
                [float(ie.attrib["ixy"]), float(ie.attrib["iyy"]), float(ie.attrib["iyz"])],
                [float(ie.attrib["ixz"]), float(ie.attrib["iyz"]), float(ie.attrib["izz"])],
            ]
        )
        assert np.all(np.linalg.eigvalsh(I) > 0.0), f"Non-PD inertia on {asset_dir.name}/{lname}"

        for vis in el.findall("visual/geometry/mesh"):
            assert (asset_dir / vis.attrib["filename"]).exists()
        for col in el.findall("collision/geometry/mesh"):
            assert (asset_dir / col.attrib["filename"]).exists()


@pytest.mark.skipif(not HAS_USD, reason="usd-core (pxr) not installed")
@pytest.mark.parametrize("asset_dir", _curated_asset_dirs(), ids=lambda p: p.name)
def test_curated_asset_openusd_schema(asset_dir: Path) -> None:
    meta = json.loads((asset_dir / "metadata.json").read_text(encoding="utf-8"))
    usda_p = asset_dir / "asset.usda"
    stage = Usd.Stage.Open(str(usda_p))
    assert stage is not None
    dp = stage.GetDefaultPrim()
    assert dp.IsValid()
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0, rel_tol=1e-9)

    if meta["articulated"]:
        assert dp.HasAPI(UsdPhysics.ArticulationRootAPI)

    rigid_bodies = 0
    colliders = 0
    joints = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_bodies += 1
            assert prim.HasAPI(UsdPhysics.MassAPI)
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            assert mass is not None and mass > 0.0
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders += 1
        if prim.IsA(UsdPhysics.Joint):
            joints += 1
        if prim.IsA(UsdGeom.Mesh):
            gm = UsdGeom.Mesh(prim)
            pts = gm.GetPointsAttr().Get()
            fvc = gm.GetFaceVertexCountsAttr().Get()
            fvi = gm.GetFaceVertexIndicesAttr().Get()
            assert pts is not None and len(pts) >= 4
            assert fvc is not None and fvi is not None and len(fvi) == sum(fvc)

    assert rigid_bodies >= 1
    assert colliders >= 1
    if meta["articulated"]:
        assert joints >= meta["dof_count"]


@pytest.mark.skipif(not HAS_MUJOCO, reason="mujoco not installed")
@pytest.mark.parametrize("asset_dir", _curated_asset_dirs(), ids=lambda p: p.name)
def test_curated_asset_mujoco_load_and_rollout(asset_dir: Path) -> None:
    meta = json.loads((asset_dir / "metadata.json").read_text(encoding="utf-8"))
    xml_p = asset_dir / "asset.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_p))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if meta["articulated"]:
        if asset_dir.name == "nist_spur_gear_meshing":
            j1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "driver_gear_joint")
            data.qfrc_applied[model.jnt_dofadr[j1]] = 0.05
        else:
            for i in range(model.nv):
                data.qvel[i] = 0.25

    for _ in range(200):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert np.all(np.isfinite(data.qacc))
    assert data.ncon == 0, f"Unexpected self-collision contacts in {asset_dir.name}: {data.ncon}"

    if asset_dir.name == "nist_spur_gear_meshing":
        j1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "driver_gear_joint")
        j2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "driven_gear_joint")
        q1 = float(data.qpos[model.jnt_qposadr[j1]])
        q2 = float(data.qpos[model.jnt_qposadr[j2]])
        assert abs(q1) > 0.1, f"Expected driver gear rotation > 0.1 rad under torque, got {q1}"
        assert math.isclose(q2 / q1, -1.4, rel_tol=0.01), f"Gear ratio {q2 / q1:.5f} != -1.4"
