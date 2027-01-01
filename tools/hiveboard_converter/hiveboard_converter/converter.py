"""High-level Universal 3D Asset -> HiveBoard Converter & YCB Batch Pipeline.

Converts arbitrary 3D meshes (.stl, .obj, .ply) onto single-cell (1-hex) or
multi-cell (2-hex, 3-hex-triangle, 3-hex-linear, custom axial (q, r), or auto)
HiveBoard bases with exact maintainer-calibrated XY socket fit tolerances,
PLA infill + optional two-material object inertia composition, guaranteed-watertight
printable STL export, and synchronized URDF + OpenUSD (.usda) + MuJoCo MJCF (.xml)
simulation packages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import trimesh

from .base import (
    BaseSpecification,
    SocketTolerance,
    build_base_convex_colliders_mm,
    build_cluster_base,
    build_transition_collar,
    cluster_major_axis_angle_rad,
    cluster_min_wall_clearance_mm,
    ground_and_fit_to_cluster,
    select_auto_footprint,
)
from .constants import (
    DEFAULT_BASE_PATH,
    DEFAULT_PLA_DENSITY_KG_M3,
    DEFAULT_PLA_EFFECTIVE_INFILL,
)
from .exporters import AssemblySpec, LinkSpec, export_all_simulation_formats
from .inertia import (
    InertialProperties,
    combine_inertial_properties,
    compute_exact_inertial_properties,
)
from .mesh_ops import (
    boolean_union_watertight,
    decompose_convex_watertight_mm,
    load_input_mesh,
    normalize_orientation,
)


# Canonical real-world masses (kg) for standard YCB benchmark objects (Calli et al., 2015)
YCB_REFERENCE_MASS_KG: dict[str, float] = {
    "002_master_chef_can": 0.414,
    "003_cracker_box": 0.411,
    "004_sugar_box": 0.514,
    "005_tomato_soup_can": 0.349,
    "006_mustard_bottle": 0.210,
    "007_tuna_fish_can": 0.171,
    "008_pudding_box": 0.187,
    "009_gelatin_box": 0.097,
    "010_potted_meat_can": 0.370,
    "011_banana": 0.066,
    "021_bleach_cleanser": 0.450,
    "024_bowl": 0.147,
    "025_mug": 0.118,
    "035_power_drill": 0.520,
    "037_scissors": 0.082,
    "040_large_marker": 0.016,
    "048_hammer": 0.665,
    "051_large_clamp": 0.125,
    "052_extra_large_clamp": 0.202,
}


@dataclass
class ConverterConfig:
    """Configuration options for converting any 3D asset onto a HiveBoard base."""

    base_path: Path = field(default_factory=lambda: DEFAULT_BASE_PATH)
    footprint: str | Sequence[tuple[int, int]] = "1-hex"  # or "auto", "2-hex", "3-hex-triangle", "3-hex-linear", "0,0;0,1"
    deck_thickness_mm: float | None = None
    socket_tolerance: SocketTolerance = field(default_factory=SocketTolerance)
    input_units: Literal["auto", "mm", "cm", "m"] = "auto"
    orientation_mode: Literal["pca_xy", "pca_upright", "stable_pose", "preserve"] = "pca_xy"
    scale_mode: Literal["shrink_to_fit", "fit", "none"] = "shrink_to_fit"
    clearance_margin_mm: float = 3.0
    max_height_mm: float | None = None
    collar_height_mm: float = 0.0
    collar_bevel_mm: float = 1.0
    collar_radial_pad_mm: float = 1.5
    mounting_embed_mm: float = 0.25
    collision_mode: Literal["convex_decomposition", "base_plus_asset_hull", "convex_hull"] = "convex_decomposition"
    # Base PLA infill model (1.24 g/cm^3 * 0.30 effective infill ~= 28.1 g per single-cell base)
    material_density_kg_m3: float = DEFAULT_PLA_DENSITY_KG_M3
    infill_factor: float = DEFAULT_PLA_EFFECTIVE_INFILL
    # Optional two-material composition: object printed/real mass separate from PLA base
    object_density_kg_m3: float | None = None
    object_infill_factor: float = 1.0
    object_mass_kg: float | None = None
    # Explicit total rigid-body mass override (overrides single & two-material density)
    target_mass_kg: float | None = None
    # Simulator export options
    board_normal: Literal["+z", "+x"] = "+z"
    fixed_base_in_sim: bool = False
    export_usd: bool = True
    export_mjcf: bool = True
    diffuse_rgb: tuple[float, float, float] = (0.68, 0.72, 0.78)
    asset_name: str | None = None


@dataclass
class ConversionResult:
    """Outputs and diagnostics from a completed HiveBoard asset conversion."""

    asset_name: str
    output_dir: Path
    combined_printable_stl: Path
    asset_visual_obj: Path
    asset_visual_mtl: Path
    asset_collision_stl: Path
    asset_urdf: Path
    asset_usda: Path | None
    asset_mjcf: Path | None
    metadata_json: Path
    metadata: dict[str, Any]
    asset_collision_stls: list[Path] = field(default_factory=list)


def build_collision_meshes(
    base_mesh_mm: trimesh.Trimesh,
    base_spec: BaseSpecification,
    asset_mesh_mm: trimesh.Trimesh,
    combined_mesh_mm: trimesh.Trimesh,
    collar_mesh_mm: trimesh.Trimesh | None = None,
    mode: Literal["convex_decomposition", "base_plus_asset_hull", "convex_hull"] = "convex_decomposition",
) -> list[trimesh.Trimesh]:
    """Generate exact, watertight convex collision pieces in mm preserving cavities and hex sockets."""
    if mode == "convex_hull":
        hull = combined_mesh_mm.convex_hull.copy()
        if hull.volume < 0.0:
            hull.invert()
        return [hull]

    base_pieces = build_base_convex_colliders_mm(base_spec)
    collar_pieces: list[trimesh.Trimesh] = []
    if collar_mesh_mm is not None:
        ch = collar_mesh_mm.convex_hull.copy()
        if ch.volume < 0.0:
            ch.invert()
        collar_pieces.append(ch)

    if mode == "base_plus_asset_hull":
        asset_hull = asset_mesh_mm.convex_hull.copy()
        if asset_hull.volume < 0.0:
            asset_hull.invert()
        return [*base_pieces, *collar_pieces, asset_hull]

    if mode == "convex_decomposition":
        asset_pieces = decompose_convex_watertight_mm(asset_mesh_mm)
        # Harden thin floor slabs seated directly on the solid base top plane by extending
        # their underside strictly inside the solid base interior (never changing any exterior
        # asset or base surface), preventing thin-shell ball tunneling in soft-contact simulators.
        z_mount = float(base_spec.top_mounting_plane_z_mm)
        z_floor_min = float(base_spec.bottom_plane_z_mm) + 2.0
        hardened_pieces: list[trimesh.Trimesh] = []
        for piece in asset_pieces:
            z0, z1 = float(piece.bounds[0, 2]), float(piece.bounds[1, 2])
            thickness = z1 - z0
            if (
                z0 <= z_mount + 0.5
                and thickness < 10.0
                and z_floor_min < z0 - 1.0
                and cluster_min_wall_clearance_mm(piece.vertices[:, :2], base_spec) >= 0.5
            ):
                z_ext = max(z_floor_min, z0 - 10.0)
                bot_pts = piece.vertices.copy()
                bot_pts[:, 2] = z_ext
                thickened = trimesh.convex.convex_hull(np.vstack([piece.vertices, bot_pts]))
                if thickened.is_watertight and thickened.volume < 0.0:
                    thickened.invert()
                hardened_pieces.append(thickened)
            else:
                hardened_pieces.append(piece)
        return [*base_pieces, *collar_pieces, *hardened_pieces]

    raise ValueError(f"Unsupported collision_mode: {mode}")


def build_collision_mesh(
    base_mesh_mm: trimesh.Trimesh,
    asset_mesh_mm: trimesh.Trimesh,
    combined_mesh_mm: trimesh.Trimesh,
    mode: Literal["convex_decomposition", "base_plus_asset_hull", "convex_hull"] = "base_plus_asset_hull",
) -> trimesh.Trimesh:
    """Backwards-compatible single-mesh collision helper (mm)."""
    if mode == "convex_hull":
        hull = combined_mesh_mm.convex_hull.copy()
        if hull.volume < 0.0:
            hull.invert()
        return hull
    if mode == "base_plus_asset_hull":
        asset_hull = asset_mesh_mm.convex_hull.copy()
        if asset_hull.volume < 0.0:
            asset_hull.invert()
        return boolean_union_watertight([base_mesh_mm, asset_hull])
    if mode == "convex_decomposition":
        pieces = decompose_convex_watertight_mm(asset_mesh_mm)
        return boolean_union_watertight([base_mesh_mm, *pieces])
    raise ValueError(f"Unsupported collision_mode: {mode}")


class HiveBoardConverter:
    """Universal converter mounting arbitrary 3D meshes onto single-cell or multi-cell HiveBoard bases."""

    def __init__(self, config: ConverterConfig | None = None) -> None:
        self.config = config or ConverterConfig()
        self.base_mesh_mm: trimesh.Trimesh | None = None
        self.base_spec: BaseSpecification | None = None
        if not (isinstance(self.config.footprint, str) and self.config.footprint.lower() == "auto"):
            self.base_mesh_mm, self.base_spec = build_cluster_base(
                footprint=self.config.footprint,
                tolerance=self.config.socket_tolerance,
                deck_thickness_mm=self.config.deck_thickness_mm,
                base_path=self.config.base_path,
            )

    def _resolve_base_for_mesh(
        self, asset_mm: trimesh.Trimesh
    ) -> tuple[trimesh.Trimesh, BaseSpecification]:
        if self.base_mesh_mm is not None and self.base_spec is not None:
            return self.base_mesh_mm, self.base_spec
        preset = select_auto_footprint(
            asset_mm,
            tolerance=self.config.socket_tolerance,
            clearance_margin_mm=self.config.clearance_margin_mm,
            base_path=self.config.base_path,
        )
        return build_cluster_base(
            footprint=preset,
            tolerance=self.config.socket_tolerance,
            deck_thickness_mm=self.config.deck_thickness_mm,
            base_path=self.config.base_path,
        )

    def convert_mesh(
        self,
        asset_mm: trimesh.Trimesh,
        output_dir: str | Path,
        asset_name: str,
        load_info: dict[str, Any] | None = None,
    ) -> ConversionResult:
        """Convert an already-loaded millimeter Trimesh into full printable & sim outputs."""
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.config

        # 1. Resolve single-cell or multi-cell cluster base
        base_mesh_mm, base_spec = self._resolve_base_for_mesh(asset_mm)

        # 2. Orientation normalization aligned to the cluster major axis
        target_angle = cluster_major_axis_angle_rad(base_spec)
        oriented_mm, orient_mat = normalize_orientation(
            asset_mm,
            mode=cfg.orientation_mode,
            target_xy_angle_rad=target_angle,
        )

        # 3. Grounding & footprint fitting over the cluster mount center
        mounted_asset_mm, fit_info = ground_and_fit_to_cluster(
            oriented_mm,
            base_spec=base_spec,
            scale_mode=cfg.scale_mode,
            clearance_margin_mm=cfg.clearance_margin_mm,
            max_height_mm=cfg.max_height_mm,
            collar_height_mm=cfg.collar_height_mm,
            mounting_embed_mm=cfg.mounting_embed_mm,
        )

        # 4. Optional chamfered printable transition collar
        base_parts = [base_mesh_mm.copy()]
        collar_mesh_mm: trimesh.Trimesh | None = None
        if cfg.collar_height_mm > 0.0:
            collar_mesh_mm = build_transition_collar(
                asset_mesh=mounted_asset_mm,
                base_spec=base_spec,
                collar_height_mm=cfg.collar_height_mm,
                collar_bevel_mm=cfg.collar_bevel_mm,
                collar_radial_pad_mm=cfg.collar_radial_pad_mm,
                embed_mm=cfg.mounting_embed_mm,
                clearance_margin_mm=cfg.clearance_margin_mm,
            )
            base_parts.append(collar_mesh_mm)

        # 5. Guaranteed-watertight manifold CSG boolean union
        combined_mm = boolean_union_watertight([*base_parts, mounted_asset_mm])
        connected_components = len(combined_mm.split(only_watertight=False))

        # 6. Verify exact base footprint preservation at Z = 0
        bottom_verts = combined_mm.vertices[
            combined_mm.vertices[:, 2] <= base_spec.bottom_plane_z_mm + 1e-3
        ]
        bottom_x_span = float(bottom_verts[:, 0].max() - bottom_verts[:, 0].min())
        bottom_y_span = float(bottom_verts[:, 1].max() - bottom_verts[:, 1].min())
        expected_x_span = float(base_mesh_mm.extents[0])
        expected_y_span = float(base_mesh_mm.extents[1])
        base_preserved = bool(
            abs(bottom_x_span - expected_x_span) < 0.05
            and abs(bottom_y_span - expected_y_span) < 0.05
            and abs(float(combined_mm.bounds[0, 2]) - base_spec.bottom_plane_z_mm) < 1e-3
        )

        # 7. Exact analytical tetrahedral inertia (single-material PLA or two-material composite)
        base_only_mesh = (
            boolean_union_watertight(base_parts) if len(base_parts) > 1 else base_mesh_mm
        )
        base_inertial = compute_exact_inertial_properties(
            base_only_mesh,
            density_kg_m3=cfg.material_density_kg_m3,
            infill_factor=cfg.infill_factor,
        )

        inertia_mode = "single_material_pla"
        object_inertial: InertialProperties | None = None
        if cfg.target_mass_kg is not None:
            inertia_mode = "target_mass_override"
            inertial = compute_exact_inertial_properties(
                combined_mm,
                target_mass_kg=cfg.target_mass_kg,
            )
        elif cfg.object_mass_kg is not None or cfg.object_density_kg_m3 is not None:
            inertia_mode = "two_material_composite"
            object_inertial = compute_exact_inertial_properties(
                mounted_asset_mm,
                density_kg_m3=(
                    cfg.object_density_kg_m3
                    if cfg.object_density_kg_m3 is not None
                    else cfg.material_density_kg_m3
                ),
                infill_factor=cfg.object_infill_factor,
                target_mass_kg=cfg.object_mass_kg,
            )
            inertial = combine_inertial_properties([base_inertial, object_inertial])
        else:
            inertial = compute_exact_inertial_properties(
                combined_mm,
                density_kg_m3=cfg.material_density_kg_m3,
                infill_factor=cfg.infill_factor,
            )

        # 8. Socket-preserving & cavity-preserving multi-piece convex colliders (mm)
        collision_meshes_mm = build_collision_meshes(
            base_mesh_mm=base_mesh_mm,
            base_spec=base_spec,
            asset_mesh_mm=mounted_asset_mm,
            combined_mesh_mm=combined_mm,
            collar_mesh_mm=collar_mesh_mm,
            mode=cfg.collision_mode,
        )

        # 9. Export printable STL (mm) + URDF + OpenUSD (.usda) + MuJoCo MJCF (.xml)
        printable_stl_path = out_dir / "combined_printable.stl"
        combined_mm.export(str(printable_stl_path), file_type="stl")

        link_name = f"{asset_name}_link"
        assembly_spec = AssemblySpec(
            name=asset_name,
            root_link=link_name,
            links=[
                LinkSpec(
                    name=link_name,
                    inertial=inertial,
                    visual_mesh_mm=combined_mm,
                    collision_meshes_mm=collision_meshes_mm,
                    material_name="hiveboard_pla",
                    diffuse_rgb=cfg.diffuse_rgb,
                    collision_approximation="convexHull",
                )
            ],
            joints=[],
            base_spec=base_spec,
            articulated=False,
            board_normal=cfg.board_normal,
            fixed_base_in_sim=cfg.fixed_base_in_sim,
        )
        sim_paths = export_all_simulation_formats(
            assembly_spec,
            out_dir=out_dir,
            export_usd=cfg.export_usd,
            export_mujoco=cfg.export_mjcf,
        )

        from .exporters import sanitize_identifier

        safe_link = sanitize_identifier(link_name)
        visual_obj_path = out_dir / "meshes" / f"{safe_link}_visual.obj"
        visual_mtl_path = out_dir / "meshes" / f"{safe_link}_visual.mtl"
        collision_stl_paths = [
            out_dir / "meshes" / f"{safe_link}_col_{idx:02d}.stl"
            for idx in range(len(collision_meshes_mm))
        ]
        collision_stl_path = collision_stl_paths[0]
        metadata_path = out_dir / "metadata.json"

        cb_min_mm = [float(x) for x in combined_mm.bounds[0]]
        cb_max_mm = [float(x) for x in combined_mm.bounds[1]]
        cb_ext_mm = [float(x) for x in combined_mm.extents]

        metadata: dict[str, Any] = {
            "schema_version": "hiveboard-asset-v1.0",
            "asset_name": asset_name,
            "articulated": False,
            "input": load_info or {"source_path": "procedural_mesh", "resolved_input_units": "mm"},
            "config": {
                "footprint": base_spec.footprint_name,
                "orientation_mode": cfg.orientation_mode,
                "scale_mode": cfg.scale_mode,
                "clearance_margin_mm": cfg.clearance_margin_mm,
                "collar_height_mm": cfg.collar_height_mm,
                "collar_bevel_mm": cfg.collar_bevel_mm,
                "mounting_embed_mm": cfg.mounting_embed_mm,
                "collision_mode": cfg.collision_mode,
                "board_normal": cfg.board_normal,
                "material_density_kg_m3": cfg.material_density_kg_m3,
                "infill_factor": cfg.infill_factor,
                "object_density_kg_m3": cfg.object_density_kg_m3,
                "object_mass_kg": cfg.object_mass_kg,
                "target_mass_kg": cfg.target_mass_kg,
                "inertia_mode": inertia_mode,
            },
            "hiveboard_base": asdict(base_spec),
            "normalization": {
                "orientation_matrix_4x4": [[float(v) for v in row] for row in orient_mat],
                **fit_info,
                "mounted_asset_bounds_min_mm": [float(x) for x in mounted_asset_mm.bounds[0]],
                "mounted_asset_bounds_max_mm": [float(x) for x in mounted_asset_mm.bounds[1]],
            },
            "combined_geometry": {
                "units_printable_stl": "mm",
                "units_simulation": "m",
                "vertex_count": int(len(combined_mm.vertices)),
                "triangle_count": int(len(combined_mm.faces)),
                "collision_piece_count": int(len(collision_meshes_mm)),
                "collision_triangle_count": int(sum(len(cm.faces) for cm in collision_meshes_mm)),
                "connected_components": int(connected_components),
                "is_watertight": bool(combined_mm.is_watertight),
                "is_winding_consistent": bool(combined_mm.is_winding_consistent),
                "collision_is_watertight": bool(all(cm.is_watertight for cm in collision_meshes_mm)),
                "euler_number": int(combined_mm.euler_number),
                "base_footprint_preserved": base_preserved,
                "bottom_seating_span_mm": [bottom_x_span, bottom_y_span],
                "bounds_min_mm": cb_min_mm,
                "bounds_max_mm": cb_max_mm,
                "extents_mm": cb_ext_mm,
                "bounds_min_m": [x * 1e-3 for x in cb_min_mm],
                "bounds_max_m": [x * 1e-3 for x in cb_max_mm],
                "extents_m": [x * 1e-3 for x in cb_ext_mm],
                "surface_area_mm2": float(combined_mm.area),
                "volume_mm3": float(combined_mm.volume),
            },
            "inertial": asdict(inertial),
            "inertial_breakdown": {
                "mode": inertia_mode,
                "base_pla_mass_kg": base_inertial.mass_kg,
                "object_mass_kg": object_inertial.mass_kg if object_inertial is not None else None,
            },
            "files": {
                "combined_printable_stl": printable_stl_path.name,
                "asset_visual_obj": f"meshes/{visual_obj_path.name}",
                "asset_visual_mtl": f"meshes/{visual_mtl_path.name}",
                "asset_collision_stl": f"meshes/{collision_stl_path.name}",
                "asset_collision_stls": [f"meshes/{p.name}" for p in collision_stl_paths],
                "asset_urdf": sim_paths["urdf"].name,
                "asset_usda": sim_paths["usda"].name if "usda" in sim_paths else None,
                "asset_mjcf": sim_paths["mjcf"].name if "mjcf" in sim_paths else None,
                "metadata_json": metadata_path.name,
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return ConversionResult(
            asset_name=asset_name,
            output_dir=out_dir,
            combined_printable_stl=printable_stl_path,
            asset_visual_obj=visual_obj_path,
            asset_visual_mtl=visual_mtl_path,
            asset_collision_stl=collision_stl_path,
            asset_collision_stls=collision_stl_paths,
            asset_urdf=sim_paths["urdf"],
            asset_usda=sim_paths.get("usda"),
            asset_mjcf=sim_paths.get("mjcf"),
            metadata_json=metadata_path,
            metadata=metadata,
        )

    def convert(self, input_mesh_path: str | Path, output_dir: str | Path) -> ConversionResult:
        """Convert a single 3D mesh file (.stl, .obj, or .ply) into HiveBoard assets."""
        input_path = Path(input_mesh_path).resolve()
        asset_name = self.config.asset_name or input_path.stem
        asset_mm, load_info = load_input_mesh(input_path, input_units=self.config.input_units)
        return self.convert_mesh(asset_mm, output_dir=output_dir, asset_name=asset_name, load_info=load_info)


def discover_ycb_meshes(ycb_dir: Path) -> list[tuple[str, Path]]:
    """Discover meshes inside a downloaded YCB dataset directory or flat mesh folder."""
    ycb_dir = Path(ycb_dir).resolve()
    if not ycb_dir.exists():
        raise FileNotFoundError(f"YCB directory not found: {ycb_dir}")

    found: list[tuple[str, Path]] = []
    # Check standard YCB subfolder layout first
    for sub in sorted(ycb_dir.iterdir()):
        if sub.is_dir():
            candidates = [
                sub / "google_16k" / "textured.obj",
                sub / "google_16k" / "nontextured.ply",
                sub / "tsdf" / "textured.obj",
                sub / "tsdf" / "nontextured.stl",
                sub / "textured.obj",
                sub / f"{sub.name}.obj",
                sub / f"{sub.name}.stl",
            ]
            for c in candidates:
                if c.exists():
                    found.append((sub.name, c))
                    break
        elif sub.suffix.lower() in {".obj", ".stl", ".ply"}:
            found.append((sub.stem, sub))
    return found


def batch_convert_ycb_directory(
    ycb_dir: str | Path,
    out_root: str | Path,
    footprint: str = "auto",
    scale_mode: Literal["shrink_to_fit", "fit", "none"] = "shrink_to_fit",
    tolerance: SocketTolerance | None = None,
    clearance_margin_mm: float = 3.0,
    collar_height_mm: float = 0.0,
    board_normal: Literal["+z", "+x"] = "+z",
) -> dict[str, Any]:
    """Batch-convert an entire YCB or arbitrary mesh directory onto HiveBoard bases."""
    ycb_path = Path(ycb_dir).resolve()
    out_path = Path(out_root).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    meshes = discover_ycb_meshes(ycb_path)
    if not meshes:
        raise FileNotFoundError(f"No .obj/.stl/.ply meshes found under {ycb_path}")

    records: list[dict[str, Any]] = []
    for name, mesh_path in meshes:
        ref_mass = YCB_REFERENCE_MASS_KG.get(name)
        cfg = ConverterConfig(
            footprint=footprint,
            socket_tolerance=tolerance or SocketTolerance(),
            scale_mode=scale_mode,
            clearance_margin_mm=clearance_margin_mm,
            collar_height_mm=collar_height_mm,
            object_mass_kg=ref_mass,
            board_normal=board_normal,
            asset_name=name,
        )
        res = HiveBoardConverter(cfg).convert(mesh_path, out_path / name)
        records.append(
            {
                "asset_name": name,
                "source_mesh": mesh_path.name,
                "footprint": res.metadata["hiveboard_base"]["footprint_name"],
                "cell_count": res.metadata["hiveboard_base"]["cell_count"],
                "mass_kg": res.metadata["inertial"]["mass_kg"],
                "watertight": res.metadata["combined_geometry"]["is_watertight"],
                "output_dir": name,
            }
        )

    manifest = {
        "schema_version": "hiveboard-batch-manifest-v1.0",
        "asset_count": len(records),
        "assets": records,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
