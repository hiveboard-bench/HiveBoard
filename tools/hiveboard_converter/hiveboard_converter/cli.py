"""Command-line interface for the HiveBoard Universal 3D Asset Converter (v1.0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .base import SocketTolerance, load_hiveboard_base
from .constants import (
    DEFAULT_BASE_PATH,
    DEFAULT_PLA_DENSITY_KG_M3,
    DEFAULT_PLA_EFFECTIVE_INFILL,
)
from .converter import ConverterConfig, HiveBoardConverter, batch_convert_ycb_directory
from .suites import generate_curated_suites


def _add_tolerance_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--socket-clearance-x-mm",
        type=float,
        default=None,
        help="Per-side X socket clearance in mm (default: 0.1765 pointy_x / 0.153 pointy_y)",
    )
    p.add_argument(
        "--socket-clearance-y-mm",
        type=float,
        default=None,
        help="Per-side Y socket clearance in mm (default: 0.153 pointy_x / 0.1765 pointy_y)",
    )
    p.add_argument(
        "--base-orientation",
        choices=["pointy_x", "pointy_y"],
        default="pointy_x",
        help="Hexagon base orientation: pointy_x (official STL) or pointy_y (default: pointy_x)",
    )


def _tolerance_from_args(args: argparse.Namespace) -> SocketTolerance:
    return SocketTolerance(
        clearance_x_mm=args.socket_clearance_x_mm,
        clearance_y_mm=args.socket_clearance_y_mm,
        orientation=args.base_orientation,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hiveboard-convert",
        description="HiveBoard v1.0 Universal 3D Asset Converter (STL + URDF + OpenUSD + MJCF).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. convert
    p_conv = sub.add_parser("convert", help="Convert a single .stl/.obj/.ply mesh onto a HiveBoard base.")
    p_conv.add_argument("input_mesh", type=Path, help="Input 3D mesh (.stl, .obj, or .ply)")
    p_conv.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory")
    p_conv.add_argument("--base", type=Path, default=DEFAULT_BASE_PATH, help="Official Base.stl/Base.obj path")
    p_conv.add_argument(
        "--footprint",
        type=str,
        default="1-hex",
        help="Footprint preset (1-hex, 2-hex, 2-hex-diag, 3-hex-triangle, 3-hex-linear, auto) or custom 'q,r;...'",
    )
    p_conv.add_argument("--deck-thickness-mm", type=float, default=None, help="Multi-cell upper bridge deck thickness (mm)")
    _add_tolerance_args(p_conv)
    p_conv.add_argument("--name", type=str, default=None, help="Override asset name")
    p_conv.add_argument("--input-units", choices=["auto", "mm", "cm", "m"], default="auto")
    p_conv.add_argument("--orientation", choices=["pca_xy", "pca_upright", "stable_pose", "preserve"], default="pca_xy")
    p_conv.add_argument("--scale-mode", choices=["shrink_to_fit", "fit", "none"], default="shrink_to_fit")
    p_conv.add_argument("--clearance-mm", type=float, default=3.0, help="Min asset clearance from deck edge (mm)")
    p_conv.add_argument("--max-height-mm", type=float, default=None, help="Optional max asset height above deck (mm)")
    p_conv.add_argument("--collar-height-mm", type=float, default=0.0, help="Chamfered transition collar height (mm)")
    p_conv.add_argument("--collar-bevel-mm", type=float, default=1.0, help="Transition collar bevel (mm)")
    p_conv.add_argument(
        "--collision-mode",
        choices=["convex_decomposition", "base_plus_asset_hull", "convex_hull"],
        default="convex_decomposition",
    )
    p_conv.add_argument("--density-kg-m3", type=float, default=DEFAULT_PLA_DENSITY_KG_M3, help="Base PLA density (kg/m^3)")
    p_conv.add_argument("--infill", type=float, default=DEFAULT_PLA_EFFECTIVE_INFILL, help="Effective PLA infill factor")
    p_conv.add_argument("--object-density-kg-m3", type=float, default=None, help="Optional separate mounted object density")
    p_conv.add_argument("--object-infill", type=float, default=1.0, help="Mounted object infill factor")
    p_conv.add_argument("--object-mass-kg", type=float, default=None, help="Optional measured object mass (kg) for two-material inertia")
    p_conv.add_argument("--target-mass-kg", type=float, default=None, help="Optional explicit total assembly mass override (kg)")
    p_conv.add_argument("--board-normal", choices=["+z", "+x"], default="+z", help="URDF/USD/MJCF board mounting normal")
    p_conv.add_argument("--no-usd", action="store_true", help="Skip OpenUSD (.usda) export")
    p_conv.add_argument("--no-mjcf", action="store_true", help="Skip MuJoCo MJCF (.xml) export")

    # 2. batch-ycb
    p_ycb = sub.add_parser("batch-ycb", help="Batch-convert a downloaded YCB or arbitrary mesh directory.")
    p_ycb.add_argument("ycb_dir", type=Path, help="Input YCB models directory")
    p_ycb.add_argument("-o", "--out-dir", type=Path, required=True, help="Output root directory")
    p_ycb.add_argument("--footprint", type=str, default="auto", help="Footprint mode (default: auto)")
    p_ycb.add_argument("--scale-mode", choices=["shrink_to_fit", "fit", "none"], default="shrink_to_fit")
    p_ycb.add_argument("--clearance-mm", type=float, default=3.0)
    p_ycb.add_argument("--collar-height-mm", type=float, default=0.0)
    p_ycb.add_argument("--board-normal", choices=["+z", "+x"], default="+z")
    _add_tolerance_args(p_ycb)

    # 3. generate-suite
    p_suite = sub.add_parser("generate-suite", help="Generate the curated YCB & Articulated NIST benchmark suites.")
    p_suite.add_argument("-o", "--out-dir", type=Path, required=True, help="Output Assets directory")
    p_suite.add_argument("--subset", choices=["all", "ycb", "nist"], default="all")
    p_suite.add_argument("--no-previews", action="store_true", help="Skip rendering preview PNG grids")
    _add_tolerance_args(p_suite)

    # 4. inspect-base
    p_insp = sub.add_parser("inspect-base", help="Print exact geometric & socket clearance audit for a base file.")
    p_insp.add_argument("--base", type=Path, default=DEFAULT_BASE_PATH)
    _add_tolerance_args(p_insp)

    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Backwards-compatible invocation: allow `hiveboard-convert mesh.obj -o out/` without explicit `convert`
    if args_list and args_list[0] not in {"convert", "batch-ycb", "generate-suite", "inspect-base", "-h", "--help"}:
        args_list = ["convert", *args_list]

    parser = _build_parser()
    args = parser.parse_args(args_list)

    if args.command == "inspect-base":
        _, spec = load_hiveboard_base(base_path=args.base, tolerance=_tolerance_from_args(args))
        from dataclasses import asdict
        print(json.dumps(asdict(spec), indent=2))
        return 0

    if args.command == "convert":
        cfg = ConverterConfig(
            base_path=args.base,
            footprint=args.footprint,
            deck_thickness_mm=args.deck_thickness_mm,
            socket_tolerance=_tolerance_from_args(args),
            input_units=args.input_units,
            orientation_mode=args.orientation,
            scale_mode=args.scale_mode,
            clearance_margin_mm=args.clearance_mm,
            max_height_mm=args.max_height_mm,
            collar_height_mm=args.collar_height_mm,
            collar_bevel_mm=args.collar_bevel_mm,
            collision_mode=args.collision_mode,
            material_density_kg_m3=args.density_kg_m3,
            infill_factor=args.infill,
            object_density_kg_m3=args.object_density_kg_m3,
            object_infill_factor=args.object_infill,
            object_mass_kg=args.object_mass_kg,
            target_mass_kg=args.target_mass_kg,
            board_normal=args.board_normal,
            export_usd=not args.no_usd,
            export_mjcf=not args.no_mjcf,
            asset_name=args.name,
        )
        res = HiveBoardConverter(cfg).convert(args.input_mesh, args.out_dir)
        cg = res.metadata["combined_geometry"]
        inert = res.metadata["inertial"]
        base = res.metadata["hiveboard_base"]
        print(f"[HiveBoard] Converted '{res.asset_name}' ({base['footprint_name']}) -> {res.output_dir}")
        print(
            f"  Extents(mm): {cg['extents_mm'][0]:.2f} x {cg['extents_mm'][1]:.2f} x {cg['extents_mm'][2]:.2f} | "
            f"Watertight={cg['is_watertight']} | Shells={cg['connected_components']} | "
            f"Mass={inert['mass_kg']*1000:.1f} g | PD={inert['is_positive_definite']}"
        )
        return 0

    if args.command == "batch-ycb":
        manifest = batch_convert_ycb_directory(
            ycb_dir=args.ycb_dir,
            out_root=args.out_dir,
            footprint=args.footprint,
            scale_mode=args.scale_mode,
            tolerance=_tolerance_from_args(args),
            clearance_margin_mm=args.clearance_mm,
            collar_height_mm=args.collar_height_mm,
            board_normal=args.board_normal,
        )
        print(f"[HiveBoard] Batch-converted {manifest['asset_count']} assets -> {args.out_dir}")
        return 0

    if args.command == "generate-suite":
        manifest = generate_curated_suites(
            out_root=args.out_dir,
            subset=args.subset,
            render_previews=not args.no_previews,
            tolerance=_tolerance_from_args(args),
        )
        print(
            f"[HiveBoard] Generated {manifest['total_assets']} curated assets "
            f"(YCB={manifest['ycb_count']}, NIST={manifest['nist_articulated_count']}) -> {args.out_dir}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
