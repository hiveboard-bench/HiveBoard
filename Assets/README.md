# HiveBoard Curated Benchmark Asset Suites (`v1.0`)

Ready-to-print and simulation-ready extended benchmark assets generated deterministically by [`tools/hiveboard_converter/`](../tools/hiveboard_converter/), calibrated to the exact HiveBoard honeycomb socket tolerances (`0.153 mm` per side flat-to-flat / `0.1765 mm` per side point-to-point) and zero-interference multi-cell cluster geometry.

Every asset ships with:
- **3D-Printable watertight `.stl`** (millimeters, Z-up, 2-manifold verified)
- **URDF (`.urdf`)** + SI-meter visual/collision `meshes/` (ROS / PyBullet / Isaac Lab compatible)
- **OpenUSD (`.usda`)** (`UsdPhysics` RigidBody / Mass / Collision / Articulation / Joint APIs, `upAxis = "Z"`, `metersPerUnit = 1.0`)
- **MuJoCo MJCF (`.xml`)** (validated with 200-step MuJoCo dynamic rollouts)
- **Machine-readable `metadata.json`** (full geometry, footprint, inertia, and protocol metadata)

Regenerate all 11 assets and overview renders deterministically via:

```bash
hiveboard-convert generate-suite -o Assets --subset all
```

---

## Subset A — Curated YCB-Compatible Everyday Object Suite (6 Assets)

Canonical YCB-dimensional everyday manipulation objects demonstrating `1-hex`, `2-hex`, and `3-hex-triangle` cluster bases, chamfered transition collars, and two-material composite inertia (canonical YCB real-world mass + PLA HiveBoard base). To batch-convert downloaded real YCB scans, use `hiveboard-convert batch-ycb <ycb_dir> -o <out_dir>`.

<p align="center">
  <img src="preview_ycb_suite.png" alt="Curated YCB Everyday Object Suite mounted on 1-hex, 2-hex, and 3-hex HiveBoard bases" width="100%">
</p>

| Asset | Footprint | Scale / Mounting | Total Mass (Obj + PLA Base) | Extents (mm) | Directory |
| --- | --- | --- | --- | --- | --- |
| `005_tomato_soup_can` | `1-hex` | 1:1 flush | `377.1 g` (`349 g + 28.1 g`) | `88.1 × 76.3 × 115.8` | [`YCB/005_tomato_soup_can/`](YCB/005_tomato_soup_can/) |
| `025_mug` | `1-hex` | `pca_xy` + `shrink_to_fit` | `146.1 g` (`118 g + 28.1 g`) | `88.1 × 76.3 × 86.8` | [`YCB/025_mug/`](YCB/025_mug/) |
| `006_mustard_bottle` | `1-hex` | 1:1 flush | `238.1 g` (`210 g + 28.1 g`) | `88.1 × 76.3 × 152.8` | [`YCB/006_mustard_bottle/`](YCB/006_mustard_bottle/) |
| `004_sugar_box` | `2-hex` | 1:1 flush | `585.9 g` (`514 g + 71.9 g`) | `88.1 × 162.9 × 193.8` | [`YCB/004_sugar_box/`](YCB/004_sugar_box/) |
| `035_power_drill` | `2-hex` | 1:1 + `2.5 mm` collar | `596.6 g` (`520 g + 76.6 g`) | `88.1 × 162.9 × 155.3` | [`YCB/035_power_drill/`](YCB/035_power_drill/) |
| `024_bowl` | `3-hex-triangle` | 1:1 flush | `255.9 g` (`147 g + 108.9 g`) | `170.1 × 162.9 × 70.8` | [`YCB/024_bowl/`](YCB/024_bowl/) |

---

## Subset B — Articulated NIST Assembly Task Board Suite (5 Multi-Body Tasks)

Articulated industrial dexterity mechanisms inspired by NIST Assembly Task Boards #1 and #2, complementing HiveBoard's core 12 attachments with coupled gear meshing, multi-profile peg insertion, intermediate M16 threading, composed connector latching, and calibrated rotary indexing.

<p align="center">
  <img src="preview_nist_suite.png" alt="Articulated NIST Assembly Task Board Suite on HiveBoard bases" width="100%">
</p>

| Task | Footprint | DOFs & Joint Types | Printable Parts | Dexterity Task Goal | Directory |
| --- | --- | --- | --- | --- | --- |
| `nist_spur_gear_meshing` | `2-hex` | 2 (`continuous` × 2, coupled `-14/10` ratio) | 3 STLs | Crank 14T driver gear `>= 360°` smoothly driving meshing 10T gear | [`NIST_Articulated/nist_spur_gear_meshing/`](NIST_Articulated/nist_spur_gear_meshing/) |
| `nist_multi_peg_insertion` | `1-hex` | 18 (`floating` 6-DOF × 3 free-body pegs + 3 hollow wells) | 4 STLs | Extract round, square, and hex pegs freely (`>60 mm`) and re-seat flush into wells | [`NIST_Articulated/nist_multi_peg_insertion/`](NIST_Articulated/nist_multi_peg_insertion/) |
| `nist_threaded_fastener` | `1-hex` | 2 (`revolute` 11-turn + coupled helical `prismatic`, `2.0 mm/rev`) | 2 STLs | Thread ISO M16×2.0 hex nut down stud (`0.5 mm/90°`, blocks straight pull) | [`NIST_Articulated/nist_threaded_fastener/`](NIST_Articulated/nist_threaded_fastener/) |
| `nist_sliding_connector_latch` | `2-hex` | 2 (`prismatic` `44 mm` + self-locking `revolute` bail `60°`) | 3 STLs | Swing locking bail open (`0°→60°`), extract/insert plug, re-engage bail to lock | [`NIST_Articulated/nist_sliding_connector_latch/`](NIST_Articulated/nist_sliding_connector_latch/) |
| `nist_rotary_valve_dial` | `1-hex` | 1 (`revolute`, `±135°`, 7 index ticks, exact 10 mm wing collider) | 2 STLs | Pinch 10 mm T-wing pointer dial and rotate to target detent within `±3°` | [`NIST_Articulated/nist_rotary_valve_dial/`](NIST_Articulated/nist_rotary_valve_dial/) |

See [`manifest.json`](manifest.json) for the complete machine-readable catalog.
