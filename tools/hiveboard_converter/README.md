# HiveBoard Universal 3D Asset Converter (`v1.0`)

Automated CAD-to-Simulation pipeline that mounts arbitrary 3D manipulation meshes (`.stl`, `.obj`, `.ply`) and articulated multi-body mechanisms onto single-cell (`1-hex`) and multi-cell (`2-hex`, `3-hex-triangle`, `3-hex-linear`, custom `(q, r)`) HiveBoard bases, exporting 3D-printable watertight STLs alongside synchronized **URDF**, **OpenUSD / Isaac Lab (`.usda`)**, and **MuJoCo MJCF (`.xml`)** physics assets.

## Key Engineering Features

1. **Exact Asymmetric XY Socket Fit Tolerance (Calibrated to `Honeycomb_Panel.stl`)**
   - Official `Honeycomb_Panel.stl` cavity: `76.60254 mm` flat-to-flat × `88.45300 mm` point-to-point, `15.0 mm` deep, `86.60254 mm` (`50√3 mm`) center-to-center pitch with `10.0 mm` inter-cell ribs.
   - Default socket-to-plug clearances: **`0.153 mm` per side flat-to-flat (`0.306 mm` total)** and **`0.1765 mm` per side point-to-point (`0.353 mm` total)** — matching official `Base.stl` (`88.100 × 76.297 × 15.0 mm`) in `pointy_x` orientation and supporting `pointy_y` or explicit independent `--socket-clearance-x-mm` / `--socket-clearance-y-mm` overrides for printer-specific XY calibration.
2. **Multi-Cell Cluster Bases (`1-hex`, `2-hex`, `3-hex`, Custom Axial `(q, r)`, `auto`)**
   - Individual socket-cleared hexagonal plugs (`Z ∈ [0, 15.0] mm`) placed on the exact `86.60254 mm` honeycomb lattice and joined by a flush upper bridge deck (`Z ∈ [15.0, 19.0] mm`) that clears the `10.0 mm` inter-cell ribs with **zero CSG interference** against `STL/Honeycomb/Honeycomb_Panel.stl`.
   - Watertight 2-manifold CSG union via `manifold3d` (`is_watertight == True`, single shell, positive volume).
3. **Standard PLA Infill & Two-Material Exact Tetrahedral Inertia**
   - Closed-form tetrahedral volume integration (Tonon / Mirtich method) in SI units (`kg`, `m`, `kg·m²`) using standard PLA density (`1.24 g/cm³ = 1240 kg/m³`) × effective infill factor (`0.30` default, matching HiveBoard's 20% core + 4-wall / 5-top-bottom print profile → `28.1 g` per single-cell base).
   - Optional two-material Parallel-Axis Theorem (Steiner) composition (`--object-mass-kg` or `--object-density-kg-m3`) combining the PLA mounting base with real-world benchmark object masses (e.g., YCB objects).
   - Principal-axis eigen-decomposition emitting exact `physics:diagonalInertia` and `physics:principalAxes` quaternions for OpenUSD.
4. **Synchronized Multi-Simulator Export & Cavity-Preserving Multi-Piece Colliders**
   - **Exact Hexagonal Base & Cavity-Guided Convex Decomposition (`--collision-mode convex_decomposition`, default)**: Preserves open interiors on concave assets (cups, mugs, bowls, hollow nuts, multi-well peg blocks) and exact hexagonal socket profiles (`38.15 mm` center-to-flat, zero honeycomb panel overlap) using dependency-free `manifold3d` convex decomposition into multi-mesh convex hulls (`meshes/{link}_col_XX.stl`) plus exact primitive colliders.
   - **Printable `.stl`** (millimeters, Z-up, 100% watertight 2-manifold).
   - **URDF (`.urdf`)**: SI meters, relative `meshes/` paths, exact tetrahedral inertia, multi-piece convex/primitive colliders, `hiveboard_socket_origin` & `hiveboard_mount_plane` frames, articulated `revolute`/`continuous`/`prismatic`/`floating` joints with limits, damping, friction, `<mimic>` (gears and helical screw threads), and optional `--board-normal +x` upright board alignment.
   - **OpenUSD / Isaac Lab (`.usda`)**: `#usda 1.0`, `upAxis = "Z"`, `metersPerUnit = 1.0`, `UsdPhysics.ArticulationRootAPI`, `RigidBodyAPI`, `MassAPI`, `CollisionAPI`, `MeshCollisionAPI` (`convexHull` per convex piece), `PhysicsRevoluteJoint` / `PrismaticJoint` / `FixedJoint`, unconstrained free-body rigid bodies for `floating` parts, and `UsdPreviewSurface` materials.
   - **MuJoCo MJCF (`.xml`)**: Standalone MJCF validated directly by `mujoco` physics probes, including rigid-PLA contact/limit defaults, direct `<worldbody>` `<freejoint>` bodies for free-body pegs, and stiffness-calibrated `<equality><joint>` coupling for meshing gears and M16×2.0 helical threads.

## Installation

```bash
cd tools/hiveboard_converter
pip install -e ".[render,sim,dev]"
```

Core conversion (`.stl`, `.urdf`, `.usda`, `.xml`) requires only `numpy`, `scipy`, `trimesh`, and `manifold3d`. Optional extras add `matplotlib` (preview grids), `mujoco` (physics rollout checks), and `usd-core` (OpenUSD `pxr` verification).

## CLI Usage

### Convert a Single `.stl` / `.obj` / `.ply` Asset

```bash
# Single-cell mount with chamfered collar and real object mass
hiveboard-convert convert path/to/mug.obj -o out/mug \
  --footprint 1-hex \
  --orientation pca_xy \
  --collar-height-mm 2.0 \
  --object-mass-kg 0.118

# Large object mounted at 1:1 scale on an auto-selected multi-cell cluster
hiveboard-convert convert path/to/sugar_box.stl -o out/sugar_box \
  --footprint auto \
  --scale-mode none \
  --object-mass-kg 0.514

# Custom 3-cell axial cluster with explicit asymmetric XY socket tolerances
hiveboard-convert convert path/to/part.obj -o out/part \
  --footprint "0,0;0,1;1,0" \
  --base-orientation pointy_y \
  --socket-clearance-x-mm 0.153 \
  --socket-clearance-y-mm 0.1765
```

### Batch-Convert a Real YCB Models Directory

```bash
hiveboard-convert batch-ycb /path/to/ycb_models -o out/ycb_hiveboard \
  --footprint auto \
  --scale-mode shrink_to_fit
```

Automatically discovers `google_16k/textured.obj`, `google_16k/nontextured.ply`, `tsdf/nontextured.stl`, or flat `.obj`/`.stl` meshes, selects the smallest compatible `1-hex` / `2-hex` / `3-hex` base, applies canonical YCB physical masses when recognized, and outputs a summary `manifest.json`.

### Regenerate the Curated YCB & Articulated NIST Suites

```bash
hiveboard-convert generate-suite -o Assets --subset all
```

### Audit Official Base Geometry & Clearances

```bash
hiveboard-convert inspect-base
```

## Verification

```bash
pytest -v tools/hiveboard_converter/tests/test_converter_v1.py
```
