# %%writefile generate_topo_rom.py
#!/usr/bin/env python3


"""
@file generate_topo_rom.py
@brief Pre-computes 3D non-planar tactile sensor topology from CSV or URDF files
       and emits a static C ROM header (MeshTopo3D_ROM) for fluxmesh_3d_core.h.

Usage:
  1) From CSV (columns: px, py, pz, nx, ny, nz):
     python3 generate_topo_rom.py --csv sensors.csv --out tactile_topo_rom.h --prefix finger_rom

  2) From URDF (parses tactile sensor link/joint origins automatically):
     python3 generate_topo_rom.py --urdf robotic_hand.urdf --link-filter tactile --out hand_topo_rom.h

  3) Built-in Sample Mode (generates a 16-ch cylindrical finger ROM if no input is given):
     python3 generate_topo_rom.py --demo --out finger_topo_rom.h
"""

import argparse
import csv
import math
import sys
import xml.etree.ElementTree as ET
from typing import List, Tuple

MAX_NEIGHBORS = 6
INVALID_IDX = 0xFFFF


def vec_norm(v: Tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def vec_normalize(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = vec_norm(v)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def parse_csv_sensors(csv_path: str) -> List[dict]:
    """
    Parses sensor 3D positions and surface normals from a CSV file.
    Expected header or columns: px, py, pz, nx, ny, nz
    (If nx, ny, nz are omitted, surface normals are estimated via local neighbor covariance.)
    """
    sensors = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                vals = [float(x.strip()) for x in row if x.strip() != ""]
            except ValueError:
                continue  # Skip header row
            if len(vals) >= 6:
                nx, ny, nz = vec_normalize((vals[3], vals[4], vals[5]))
                sensors.append({
                    "pos": (vals[0], vals[1], vals[2]),
                    "norm": (nx, ny, nz),
                    "has_norm": True,
                })
            elif len(vals) >= 3:
                sensors.append({
                    "pos": (vals[0], vals[1], vals[2]),
                    "norm": (0.0, 0.0, 1.0),
                    "has_norm": False,
                })
    return sensors


def parse_urdf_sensors(urdf_path: str, link_filter: str) -> List[dict]:
    """
    Extracts tactile sensor frame origins and Z-axis surface normals from a URDF file.
    Assumes each tactile taxel joint/link frame has its +Z axis pointing outward along the surface normal.
    """
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    sensors = []

    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is None:
            continue
        child_name = child.attrib.get("link", "")
        if link_filter and (link_filter.lower() not in child_name.lower()):
            continue

        origin = joint.find("origin")
        xyz = (0.0, 0.0, 0.0)
        rpy = (0.0, 0.0, 0.0)
        if origin is not None:
            if "xyz" in origin.attrib:
                parts = [float(x) for x in origin.attrib["xyz"].split()]
                xyz = (parts[0], parts[1], parts[2])
            if "rpy" in origin.attrib:
                parts = [float(x) for x in origin.attrib["rpy"].split()]
                rpy = (parts[0], parts[1], parts[2])

        # Compute +Z column of RPY rotation matrix (R_z(yaw) * R_y(pitch) * R_x(roll))
        roll, pitch, yaw = rpy
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        nx = cy * sp * cr + sy * sr
        ny = sy * sp * cr - cy * sr
        nz = cp * cr
        norm = vec_normalize((nx, ny, nz))

        sensors.append({
            "pos": xyz,
            "norm": norm,
            "has_norm": True,
        })

    return sensors


def generate_demo_cylinder(rings: int = 4, sectors: int = 4, radius_mm: float = 10.0, pitch_mm: float = 8.0) -> List[dict]:
    sensors = []
    for r in range(rings):
        z = r * pitch_mm
        for s in range(sectors):
            theta = (2.0 * math.pi * s) / sectors
            nx, ny, nz = math.cos(theta), math.sin(theta), 0.0
            px, py, pz = radius_mm * nx, radius_mm * ny, z
            sensors.append({
                "pos": (px, py, pz),
                "norm": (nx, ny, nz),
                "has_norm": True,
            })
    return sensors


def estimate_missing_normals(sensors: List[dict]) -> None:
    """
    If normal vectors were not provided in CSV, estimates outward unit normals
    via cross-products of nearest neighbor vectors relative to the mesh centroid.
    """
    n = len(sensors)
    if n < 3:
        return
    cx = sum(s["pos"][0] for s in sensors) / n
    cy = sum(s["pos"][1] for s in sensors) / n
    cz = sum(s["pos"][2] for s in sensors) / n

    for i in range(n):
        if sensors[i]["has_norm"]:
            continue
        pi = sensors[i]["pos"]
        dists = []
        for j in range(n):
            if i == j:
                continue
            pj = sensors[j]["pos"]
            d = vec_norm((pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]))
            dists.append((d, j))
        dists.sort(key=lambda x: x[0])

        p1 = sensors[dists[0][1]]["pos"]
        p2 = sensors[dists[1][1]]["pos"]
        v1 = (p1[0] - pi[0], p1[1] - pi[1], p1[2] - pi[2])
        v2 = (p2[0] - pi[0], p2[1] - pi[1], p2[2] - pi[2])

        nx = v1[1] * v2[2] - v1[2] * v2[1]
        ny = v1[2] * v2[0] - v1[0] * v2[2]
        nz = v1[0] * v2[1] - v1[1] * v2[0]

        # Orient normal outward away from mesh centroid
        out_vec = (pi[0] - cx, pi[1] - cy, pi[2] - cz)
        if (nx * out_vec[0] + ny * out_vec[1] + nz * out_vec[2]) < 0.0:
            nx, ny, nz = -nx, -ny, -nz

        sensors[i]["norm"] = vec_normalize((nx, ny, nz))
        sensors[i]["has_norm"] = True


def build_knn_topology(sensors: List[dict], max_cutoff_dist: float) -> List[dict]:
    """
    Finds up to MAX_NEIGHBORS (6) nearest Euclidean neighbors for each 3D sensor node
    and pre-computes inverse-square weights (1/d^2) and unit direction vectors.
    """
    n = len(sensors)
    topo_entries = []

    for i in range(n):
        pi = sensors[i]["pos"]
        ni = sensors[i]["norm"]

        candidates = []
        for j in range(n):
            if i == j:
                continue
            pj = sensors[j]["pos"]
            dx = pj[0] - pi[0]
            dy = pj[1] - pi[1]
            dz = pj[2] - pi[2]
            d2 = dx * dx + dy * dy + dz * dz
            dist = math.sqrt(d2)
            if dist > 1e-9 and (max_cutoff_dist <= 0.0 or dist <= max_cutoff_dist):
                candidates.append((dist, d2, j, dx / dist, dy / dist, dz / dist))

        candidates.sort(key=lambda x: x[0])
        selected = candidates[:MAX_NEIGHBORS]

        nbr_idx = [INVALID_IDX] * MAX_NEIGHBORS
        inv_d2  = [0.0] * MAX_NEIGHBORS
        ux      = [0.0] * MAX_NEIGHBORS
        uy      = [0.0] * MAX_NEIGHBORS
        uz      = [0.0] * MAX_NEIGHBORS

        for k, (_, d2, j, dir_x, dir_y, dir_z) in enumerate(selected):
            nbr_idx[k] = j
            inv_d2[k]  = 1.0 / d2
            ux[k]      = dir_x
            uy[k]      = dir_y
            uz[k]      = dir_z

        topo_entries.append({
            "nbr_idx": nbr_idx,
            "inv_d2": inv_d2,
            "ux": ux,
            "uy": uy,
            "uz": uz,
            "norm": ni,
            "pos": pi,
        })

    return topo_entries


def emit_c_header(topo_entries: List[dict], out_path: str, prefix: str) -> None:
    guard = f"{prefix.upper()}_H"
    num_nodes = len(topo_entries)

    lines = [
        "/**",
        f" * @file {out_path}",
        f" * @brief Auto-generated 3D Tactile Topology ROM Table ({num_nodes} channels).",
        " *        Generated by tools/generate_topo_rom.py for fluxmesh_3d_core.h.",
        " */",
        "",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        '#include "fluxmesh_3d_core.h"',
        "",
        f"#define {prefix.upper()}_NUM_SENSORS {num_nodes}u",
        "",
        f"static const MeshTopo3D_ROM {prefix}_table[{prefix.upper()}_NUM_SENSORS] = {{",
    ]

    for idx, entry in enumerate(topo_entries):
        nbr_str = ", ".join(
            f"0x{x:04X}u" if x == INVALID_IDX else f"{x:2d}u" for x in entry["nbr_idx"]
        )
        inv_str = ", ".join(f"{x:.12e}" for x in entry["inv_d2"])
        ux_str  = ", ".join(f"{x:+.12f}" for x in entry["ux"])
        uy_str  = ", ".join(f"{x:+.12f}" for x in entry["uy"])
        uz_str  = ", ".join(f"{x:+.12f}" for x in entry["uz"])
        nx, ny, nz = entry["norm"]
        px, py, pz = entry["pos"]

        lines.extend([
            f"    /* Node [{idx:03d}] */ {{",
            f"        .nbr_idx = {{ {nbr_str} }},",
            f"        .inv_d2  = {{ {inv_str} }},",
            f"        .ux      = {{ {ux_str} }},",
            f"        .uy      = {{ {uy_str} }},",
            f"        .uz      = {{ {uz_str} }},",
            f"        .nx = {nx:+.12f}, .ny = {ny:+.12f}, .nz = {nz:+.12f},",
            f"        .px = {px:+.12f}, .py = {py:+.12f}, .pz = {pz:+.12f}",
            "    }," if idx < num_nodes - 1 else "    }",
        ])

    lines.extend([
        "};",
        "",
        f"#endif /* {guard} */",
        "",
    ])

    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[SUCCESS] Generated '{out_path}' with {num_nodes} 3D tactile nodes (const ROM).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static C ROM 3D topology for FluxMesh.")
    parser.add_argument("--csv", type=str, help="Input CSV file with columns: px, py, pz, nx, ny, nz")
    parser.add_argument("--urdf", type=str, help="Input URDF file containing tactile sensor links/joints")
    parser.add_argument("--link-filter", type=str, default="tactile", help="Substring filter for URDF link names")
    parser.add_argument("--demo", action="store_true", help="Generate default 16-Ch cylindrical finger ROM")
    parser.add_argument("--cutoff", type=float, default=0.0, help="Max neighbor distance cutoff (0 = disabled)")
    parser.add_argument("--out", type=str, default="tactile_topo_rom.h", help="Output C header path")
    parser.add_argument("--prefix", type=str, default="tactile_rom", help="C symbol prefix")
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end ROM generation & GCC compile check")

    args = parser.parse_args()

    if args.self_test:
        run_end_to_end_test()
        return

    if args.csv:
        sensors = parse_csv_sensors(args.csv)
    elif args.urdf:
        sensors = parse_urdf_sensors(args.urdf, args.link_filter)
    elif args.demo:
        sensors = generate_demo_cylinder()
    else:
        parser.print_help()
        sys.exit(1)

    if len(sensors) < 2:
        print("[ERROR] At least 2 valid 3D sensor nodes are required.", file=sys.stderr)
        sys.exit(1)

    estimate_missing_normals(sensors)
    topo_entries = build_knn_topology(sensors, args.cutoff)
    emit_c_header(topo_entries, args.out, args.prefix)


def run_end_to_end_test() -> None:
    """
    End-to-End Verification:
    1) Generates a temporary 3D curved sensor CSV (without normals to test normal estimation)
    2) Parses CSV -> Builds 6-NN ROM -> Emits C header
    3) Compiles & executes a C sanity harness against fluxmesh_3d_core.h via GCC
    """
    import os
    import subprocess
    import tempfile

    print("[SELF-TEST] Running End-to-End 3D ROM Generation & C Kernel Integration Test...")

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_curved_pad.csv")
        rom_h_path = os.path.join(tmpdir, "generated_test_rom.h")
        c_test_path = os.path.join(tmpdir, "verify_rom.c")
        bin_path = os.path.join(tmpdir, "verify_rom")

        # 1. Create synthetic 12-node spherical cap sensor coordinates (px, py, pz only)
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("px,py,pz\n")
            radius = 15.0
            for ring in range(3):
                phi = 0.25 * (ring + 1)
                for sec in range(4):
                    theta = (math.pi / 2.0) * sec
                    px = radius * math.sin(phi) * math.cos(theta)
                    py = radius * math.sin(phi) * math.sin(theta)
                    pz = radius * math.cos(phi)
                    f.write(f"{px:.6f},{py:.6f},{pz:.6f}\n")

        # 2. Run pipeline: CSV -> Normal Estimation -> 6-NN Topology -> C Header
        sensors = parse_csv_sensors(csv_path)
        estimate_missing_normals(sensors)
        topo_entries = build_knn_topology(sensors, max_cutoff_dist=20.0)
        emit_c_header(topo_entries, rom_h_path, prefix="test_cap")

        # 3. Generate minimal C verification harness linking fluxmesh_3d_core.h
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if not os.path.exists(os.path.join(repo_root, "fluxmesh_3d_core.h")):
            repo_root = os.getcwd()

        c_code = f"""
#include <stdio.h>
#include <math.h>
#include "fluxmesh_3d_core.h"
#include "{rom_h_path}"

int main(void) {{
    TactileCell32 cells[TEST_CAP_NUM_SENSORS];
    MeshNode3D_64 nodes[TEST_CAP_NUM_SENSORS];
    float sigs[TEST_CAP_NUM_SENSORS];

    for (uint16_t i = 0; i < TEST_CAP_NUM_SENSORS; ++i) {{
        fluxmesh_3d_cell_init(&cells[i]);
        fluxmesh_3d_node_init(&nodes[i]);
        float raw = (i == 2) ? 2.0e6f : (10.0f + (float)i);
        sigs[i] = fluxmesh_3d_cell_step(&cells[i], raw, 0.99f, 0.12f);
    }}

    double max_ortho_err = 0.0;
    for (uint16_t i = 0; i < TEST_CAP_NUM_SENSORS; ++i) {{
        MeshVec3D_64 v = fluxmesh_3d_core_step(&nodes[i], &test_cap_table[i], sigs, TEST_CAP_NUM_SENSORS);
        double dot = test_cap_table[i].nx * v.dx + test_cap_table[i].ny * v.dy + test_cap_table[i].nz * v.dz;
        if (fabs(dot) > max_ortho_err) max_ortho_err = fabs(dot);
    }}

    printf("[C-VERIFY] Nodes=%u | MaxTangentOrthoErr=%.2e\\n", TEST_CAP_NUM_SENSORS, max_ortho_err);
    return (max_ortho_err < 1e-15) ? 0 : 1;
}}
"""

        with open(c_test_path, "w", encoding="utf-8") as f:
            f.write(c_code)

        # 4. Compile & execute with GCC if available
        cmd = ["gcc", "-O3", "-Wall", f"-I{repo_root}", f"-I{tmpdir}", c_test_path, "-lm", "-o", bin_path]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[ERROR] GCC compilation failed:\n{res.stderr}", file=sys.stderr)
            sys.exit(1)

        run_res = subprocess.run([bin_path], capture_output=True, text=True)
        print(run_res.stdout.strip())
        if run_res.returncode == 0:
            print("[SELF-TEST] PASSED: Generated C ROM header compiles and preserves 3D tangent orthogonality.")
        else:
            print("[SELF-TEST] FAILED: Orthogonality threshold exceeded.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()


# !python3 generate_topo_rom.py --self-test
