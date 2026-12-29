"""Official HiveBoard geometric, socket tolerance, and material constants.

All nominal board and socket dimensions are verified directly against the
repository's official CAD/STL hardware files:
  - ``STL/Honeycomb/Honeycomb_Panel.stl`` (7-cell socket board, Z in [0, 20] mm)
  - ``Simulation/Honeycomb/meshes/Mesh.obj`` (single outer cell: 100.0 x 86.60254 mm)
  - ``tools/hiveboard_converter/assets/Base.stl`` (official single-cell plug: 88.100 x 76.297 x 15.0 mm)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

# Default blank official single-cell HiveBoard hexagonal plug (mm)
DEFAULT_BASE_PATH = Path(__file__).resolve().parent.parent / "assets" / "Base.stl"

# ---------------------------------------------------------------------------
# Official Honeycomb Panel Lattice & Socket Cavity (millimeters)
# ---------------------------------------------------------------------------
# Outer cell hexagon circumradius in Honeycomb_Panel.stl is exactly 50.0 mm
# (100.0 mm point-to-point, 86.602540 mm flat-to-flat), with 10.0 mm inter-cell
# structural ribs between adjacent sockets and a 5.0 mm bottom seating floor.
HONEYCOMB_CELL_CIRCUMRADIUS_MM = 50.0
HONEYCOMB_CELL_PITCH_MM = 50.0 * math.sqrt(3.0)  # 86.6025403784 mm center-to-center
HONEYCOMB_WALL_THICKNESS_MM = 10.0
HONEYCOMB_FLOOR_HEIGHT_MM = 5.0
HONEYCOMB_PANEL_HEIGHT_MM = 20.0
HONEYCOMB_SOCKET_DEPTH_MM = HONEYCOMB_PANEL_HEIGHT_MM - HONEYCOMB_FLOOR_HEIGHT_MM  # 15.0 mm

# Exact interior socket cavity measured on Honeycomb_Panel.stl (Z in [5.0, 20.0] mm)
HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM = HONEYCOMB_CELL_PITCH_MM - HONEYCOMB_WALL_THICKNESS_MM  # 76.602540 mm
HONEYCOMB_SOCKET_POINT_TO_POINT_MM = HONEYCOMB_SOCKET_FLAT_TO_FLAT_MM * 2.0 / math.sqrt(3.0)  # 88.452995 mm

# ---------------------------------------------------------------------------
# Official Asymmetric Socket-to-Plug Fit Clearances (millimeters)
# ---------------------------------------------------------------------------
# Exact press-fit clearances between Honeycomb_Panel.stl sockets and printed bases:
#   - Flat-to-flat axis:  0.153 mm per side  (0.306 mm total)
#   - Point-to-point axis: 0.1765 mm per side (0.353 mm total)
# Note: 0.153 / 0.1765 = 0.86685 ~= sqrt(3)/2, corresponding to uniform 0.153 mm
# face-normal offset across all six hexagonal faces.
DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM = 0.153
DEFAULT_SOCKET_CLEARANCE_FLAT_TOTAL_MM = 2.0 * DEFAULT_SOCKET_CLEARANCE_FLAT_PER_SIDE_MM  # 0.306 mm
DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM = 0.1765
DEFAULT_SOCKET_CLEARANCE_POINT_TOTAL_MM = 2.0 * DEFAULT_SOCKET_CLEARANCE_POINT_PER_SIDE_MM  # 0.353 mm

# Nominal official printed Base.stl dimensions (pointy along X, flat along Y)
OFFICIAL_HEX_POINT_TO_POINT_MM = 88.100  # 88.4530 - 0.3530 mm
OFFICIAL_HEX_CIRCUMRADIUS_MM = OFFICIAL_HEX_POINT_TO_POINT_MM / 2.0  # 44.050 mm
OFFICIAL_HEX_INRADIUS_MM = OFFICIAL_HEX_CIRCUMRADIUS_MM * math.sqrt(3.0) / 2.0  # 38.148418 mm
OFFICIAL_HEX_FLAT_TO_FLAT_MM = 2.0 * OFFICIAL_HEX_INRADIUS_MM  # 76.296836 mm
OFFICIAL_BASE_HEIGHT_MM = 15.0

# Default upper bridge deck thickness for multi-cell clusters (sits above Z = 15.0 mm panel rim)
DEFAULT_MULTICELL_DECK_THICKNESS_MM = 4.0

# ---------------------------------------------------------------------------
# Standard PLA Material Profile (matches HiveBoard README printing profile)
# ---------------------------------------------------------------------------
# Solid PLA filament density: 1.24 g/cm^3 = 1240 kg/m^3.
# Effective volumetric infill factor 0.30 models HiveBoard's recommended
# 20% core infill + 4 perimeter walls (1.6 mm) + 5 top/bottom layers (1.0 mm),
# yielding ~28.1 g for a standard single-cell hexagonal base (within 25-35 g).
DEFAULT_PLA_DENSITY_KG_M3 = 1240.0
DEFAULT_PLA_EFFECTIVE_INFILL = 0.30

# Outward unit normals of the 6 flat faces for pointy-X (default) and pointy-Y hexagons
_HEX_FACE_ANGLES_POINTY_X_RAD = np.deg2rad([30.0, 90.0, 150.0, 210.0, 270.0, 330.0])
HEX_FACE_NORMALS_POINTY_X_2D = np.column_stack(
    [np.cos(_HEX_FACE_ANGLES_POINTY_X_RAD), np.sin(_HEX_FACE_ANGLES_POINTY_X_RAD)]
)

_HEX_FACE_ANGLES_POINTY_Y_RAD = np.deg2rad([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
HEX_FACE_NORMALS_POINTY_Y_2D = np.column_stack(
    [np.cos(_HEX_FACE_ANGLES_POINTY_Y_RAD), np.sin(_HEX_FACE_ANGLES_POINTY_Y_RAD)]
)

# Backwards-compatible alias
HEX_FACE_NORMALS_2D = HEX_FACE_NORMALS_POINTY_X_2D

# Six adjacent axial hex neighbor offsets (q, r)
AXIAL_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, -1),
    (-1, 1),
)

# Canonical multi-cell cluster presets (all fit directly onto the 7-cell Honeycomb_Panel.stl)
FOOTPRINT_PRESETS: dict[str, tuple[tuple[int, int], ...]] = {
    "1-hex": ((0, 0),),
    "2-hex": ((0, 0), (0, 1)),
    "2-hex-diag": ((0, 0), (1, 0)),
    "3-hex-triangle": ((0, 0), (0, 1), (1, 0)),
    "3-hex-linear": ((0, -1), (0, 0), (0, 1)),
}
