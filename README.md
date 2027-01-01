# Physical AI Tactile Spinal Kernel (3D FluxMesh + Incipient Slip Control)

A bare-metal, lock-free, **100% branchless real-time data-plane kernel** engineered for Physical AI, dexterous robotic hands, and non-planar tactile sensor arrays.

Derived from the [FluxMesh neural bypass architecture](https://github.com/PJHkorea/consciousness-auto-rotation-artificial-neural-bypass), this kernel acts as a deterministic **spinal reflex layer** beneath high-level AI orchestrators (VLA / tensor planners). It isolates damaged tactile cells (`-99.0f`), reroutes signal flow along 3D curved surfaces via tangent-plane cross-product curl (`n × G`), and detects incipient object slip within **1 millisecond (1 kHz)** without dynamic allocation, transcendental functions (`exp`, `sqrt`, `acos`), or branching instructions.


---

## 1. 3-Layer Spinal Reflex Architecture

```text
[3D Non-Planar Tactile Array: 16-Ch Cylindrical Finger / Curved Joint Mesh]
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: 32-Bit Peripheral Cell Core (fluxmesh_3d_core.h)                │
│  • Orthogonal State Spin   : 2D rotation cancels local white noise       │
│  • Scalar Joseph Form      : Prevents covariance underflow/negativity    │
│  • Padé [1/2] Energy Gate  : Crushes high-amplitude burst spikes         │
│  • Apoptosis Latch         : Permanently locks dead cells (-99.0f)       │
└──────────────────────────────────────────────────────────────────────────┘
                                   │ (Filtered Scalar Signals)
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: 64-Bit 3D Surface Mesh Core (fluxmesh_3d_core.h)                │
│  • Pre-Computed ROM Topo   : Fixed 6-neighbor 3D geometry & 1/d² weights │
│  • Branchless Masking      : Bitwise OOB & dead-cell exclusion           │
│  • Tangent Curl Rerouting  : V_curl = (Normal × Gradient) / (1 + |G|²)   │
└──────────────────────────────────────────────────────────────────────────┘
                                   │ (3D Tangent Curl Vector Field)
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: Incipient Slip & Torque Compensator (fluxmesh_slip_torque.h)    │
│  • Dual-Mode Aggregation   : Sums r × V moments & sum(V) gravity shear   │
│  • No-Sqrt Spin & Cutoff   : Detects torsion + cuts boost on deceleration│
│  • Fault-Immune Masking    : Suppresses false torque spikes on cell loss │
│  • Asymmetric Ratchet      : Fast-grip boost + slow-release decay        │
│  • Runtime Adaptive Gains  : VLA-tunable threshold/gain/decay per object │
└──────────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
            [1 kHz Servo Actuator Torque Command (Clamped Nm)]

```

---
## 2. Core Engineering Principles

* **Zero-Branch Deterministic Execution (Constant-Time WCET):** All inner loops in `fluxmesh_3d_core.h` and `fluxmesh_slip_torque.h` eliminate `if/continue` jumps and short-circuit operators (`&&`, `||`) in favor of bitwise masks (`&`) and conditional moves (`cmov`). Execution latency remains invariant regardless of active fault counts.
* **3D Curved Surface Curl Rerouting (`n × G`):** Instead of solving 3D partial differential equations on curved robotic links, Layer 2 computes the cross product between the pre-computed surface unit normal (`nx, ny, nz`) and the 3D spatial gradient (`gx, gy, gz`). This forces rerouted signals to flow strictly along the local tangent plane around damaged sensors (`TangentOrthoErr ≈ 0.0e+00`).
* **Dual-Mode Fault-Immune Incipient Slip Control:** Simultaneously aggregates 3D rotational moments (`r × V`) and gravity-aligned translational shear (`sum V`) with deceleration anti-crush gating (`0.99` hysteresis), while masking topology transition ticks (`alive != prev_alive`) so sudden sensor destruction never triggers false crushing spikes on fragile objects.
* **VLA-Tunable Material Adaptation:** High-level vision-language-action (VLA) planners can dynamically update `slip_threshold`, `grip_gain`, `decay_rate`, and multi-finger cooperative assist ratios at runtime without stalling the 1 kHz loop—seamlessly switching between delicate objects (e.g., glassware) and heavy tools.
* **Ultra-Low Thermal & Power Footprint:** All states fit inside FPU registers without heap allocation (`malloc`) or heavy math calls, consuming **~0.77 µs per tick** (`0.077%` of a 1 kHz real-time budget) on standard 64-bit processors and fitting within **~8.5 KB** on bare-metal MCUs.


---

## 3. Repository Structure

```text
physical-ai-tactile-spinal-kernel/
├── README.md                    # Architecture overview, math formulation, and verification logs
├── fluxmesh_3d_core.h           # Layer 1 (32-bit cell filter) & Layer 2 (64-bit 3D tangent curl router)
├── fluxmesh_slip_torque.h       # Layer 3 (Branchless incipient slip detector & fast-grip torque compensator)
├── generate_topo_rom.py         # Offline Python compiler converting CSV/URDF sensor meshes into const C ROM headers
├── main.c                       # 16-Ch cylindrical robot finger dual-telemetry & 100k-tick WCET benchmark
├── multi_finger_demo.c          # 5-Finger (80-Ch) dexterous hand multi-cluster & orchestrator benchmark
├── test_gain_guards.c           # Unit verification for VLA runtime gain bounds & NaN rejection
├── examples/
│   ├── mcu_firmware_port.c      # Bare-metal ARM Cortex-M / RISC-V firmware template (DMA ping-pong & WFI)
│   ├── zero_copy_bridge.cpp     # Zero-copy, read-only Python/PyTorch (pybind11) VLA integration bridge
│   ├── test_zero_copy_bridge.py # Verification script for zero-copy pointer identity & VLA gain guards
│   ├── gym_tactile_env.py       # Dual-rate (50 Hz RL <-> 1 kHz C kernel) Gymnasium environment
│   ├── train_ppo_demo.py        # Fast Stable-Baselines3 PPO policy training demo over C spinal kernel
│   └── train_material_ppo.py    # Material-adaptive PPO conditioning (Fragile Glass vs. Heavy Tool)
├── docs/
│   └── DERIVATION.md            # Mathematical proofs (Joseph Form, Padé [1/2], n×G curl, no-sqrt spin)
└── colab/                       # 25-step Google Colab execution track reproducing all C, MCU, and RL demos

```


---

## 4. Build & Verification

> **Compiler Warning:** Always compile with `-O2` or `-O3`. **Never use `-ffast-math` or `-Ofast`**, as they violate IEEE-754 standards and strip out the NaN self-inequality guard (`raw_in != raw_in`).

```bash
gcc -O3 -Wall main.c -lm -o fluxmesh_3d_full_verify && ./fluxmesh_3d_full_verify
```

### Verified Simulation Scenarios (`main.c`)
1. **Normal Steady Grip (`Tick 000–029`):** Maintains baseline `1.500 Nm` grip with `0.00000` slip score.
2. **Event 1 — Incipient Object Slip (`Tick 030–045`):** Detects downward pressure shift and torsion within **1 ms (`Tick 031`)**, boosting grip torque to `4.500 Nm` before smoothly decaying.
3. **Event 2 — Sensor #6 Blast & Apoptosis (`Tick 080–105`):** Injects `2.0e6f` fault surge into Sensor #6; neighboring Sensor #5 activates tangent rerouting (`Alive: 15/16`) while fault-masking prevents false torque spikes.
4. **Event 3 — Post-Fault 2nd Slip (`Tick 110–125`):** Re-triggers rapid torque compensation (`4.500 Nm`) even while operating with a permanently isolated sensor channel.

### Terminal Benchmark Output




```text
========================================================================================
 [DUAL TELEMETRY VERIFICATION] Micro 3D Tangent Curl + Macro Slip Torque Control
========================================================================================
[Tick 000 | Normal Steady Grip       ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.06598, -0.00000, +0.00297) | OrthoErr=0.0e+00
[Tick 005 | Normal Steady Grip       ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.12206, -0.00000, +0.00681) | OrthoErr=0.0e+00
[Tick 010 | Normal Steady Grip       ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.09201, -0.00000, +0.00555) | OrthoErr=0.0e+00
[Tick 015 | Normal Steady Grip       ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.02864, -0.00000, +0.00184) | OrthoErr=0.0e+00
[Tick 020 | Normal Steady Grip       ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.04134, +0.00000, -0.00260) | OrthoErr=0.0e+00
[Tick 025 | Normal Steady Grip       ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.09234, +0.00000, -0.00600) | OrthoErr=7.7e-34
[Tick 030 | EVENT 1: Incipient Slip  ] Alive:16/16 | Slip:0.00000 | Torque:1.500 Nm (+0.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.10909, +0.00000, -0.00716) | OrthoErr=7.7e-34
[Tick 031 | EVENT 1: Incipient Slip  ] Alive:16/16 | Slip:13.43453 | Torque:4.500 Nm (+3.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.10854, +0.00000, -0.00718) | OrthoErr=0.0e+00
[Tick 035 | EVENT 1: Incipient Slip  ] Alive:16/16 | Slip:0.34479 | Torque:4.500 Nm (+3.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.10622, +0.00000, -0.00669) | OrthoErr=7.7e-34
[Tick 040 | EVENT 1: Incipient Slip  ] Alive:16/16 | Slip:0.11347 | Torque:4.485 Nm (+2.985)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.08101, +0.00000, -0.00643) | OrthoErr=0.0e+00
[Tick 045 | EVENT 1: Incipient Slip  ] Alive:16/16 | Slip:0.00000 | Torque:4.411 Nm (+2.911)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.02975, +0.00000, -0.00257) | OrthoErr=0.0e+00
[Tick 050 | Stabilized (Slow Release)] Alive:16/16 | Slip:0.00000 | Torque:4.339 Nm (+2.839)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.05503, -0.00000, +0.00403) | OrthoErr=3.9e-34
[Tick 055 | Stabilized (Slow Release)] Alive:16/16 | Slip:0.29882 | Torque:4.500 Nm (+3.000)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.11323, -0.00000, +0.00886) | OrthoErr=0.0e+00
[Tick 060 | Stabilized (Slow Release)] Alive:16/16 | Slip:0.05068 | Torque:4.455 Nm (+2.955)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.12681, -0.00000, +0.01027) | OrthoErr=0.0e+00
[Tick 065 | Stabilized (Slow Release)] Alive:16/16 | Slip:0.00179 | Torque:4.382 Nm (+2.882)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.09398, -0.00000, +0.00788) | OrthoErr=0.0e+00
[Tick 070 | Stabilized (Slow Release)] Alive:16/16 | Slip:0.00000 | Torque:4.311 Nm (+2.811)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(+0.02698, -0.00000, +0.00251) | OrthoErr=0.0e+00
[Tick 075 | Stabilized (Slow Release)] Alive:16/16 | Slip:0.00000 | Torque:4.241 Nm (+2.741)
   └─ WatchCell(#5) Reroute:NORMAL | 3D Curl=(-0.04818, +0.00000, -0.00379) | OrthoErr=0.0e+00
[Tick 080 | EVENT 2: Sensor #6 Fault ] Alive:16/16 | Slip:0.00000 | Torque:4.485 Nm (+2.985)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.10202, +0.00000, -0.00080) | OrthoErr=7.7e-34
[Tick 085 | EVENT 2: Sensor #6 Fault ] Alive:16/16 | Slip:0.01806 | Torque:4.411 Nm (+2.911)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.11633, +0.00000, -0.00422) | OrthoErr=0.0e+00
[Tick 090 | EVENT 2: Sensor #6 Fault ] Alive:15/16 | Slip:0.00000 | Torque:4.339 Nm (+2.839)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.08795, +0.00000, -0.00605) | OrthoErr=7.7e-34
[Tick 091 | EVENT 2: Sensor #6 Fault ] Alive:15/16 | Slip:0.07058 | Torque:4.325 Nm (+2.825)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.07783, +0.00000, -0.00615) | OrthoErr=0.0e+00
[Tick 095 | EVENT 2: Sensor #6 Fault ] Alive:15/16 | Slip:0.02016 | Torque:4.269 Nm (+2.769)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.02737, +0.00000, -0.00557) | OrthoErr=0.0e+00
[Tick 100 | EVENT 2: Sensor #6 Fault ] Alive:15/16 | Slip:0.00142 | Torque:4.200 Nm (+2.700)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(+0.04207, -0.00000, -0.00292) | OrthoErr=3.9e-34
[Tick 105 | EVENT 2: Sensor #6 Fault ] Alive:15/16 | Slip:0.00815 | Torque:4.133 Nm (+2.633)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(+0.09310, -0.00000, +0.00082) | OrthoErr=7.7e-34
[Tick 110 | EVENT 3: Fault + 2nd Slip] Alive:15/16 | Slip:0.21700 | Torque:4.347 Nm (+2.847)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(+0.10790, -0.00000, +0.00418) | OrthoErr=0.0e+00
[Tick 112 | EVENT 3: Fault + 2nd Slip] Alive:15/16 | Slip:0.16469 | Torque:4.500 Nm (+3.000)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(+0.10138, -0.00000, +0.00492) | OrthoErr=7.7e-34
[Tick 115 | EVENT 3: Fault + 2nd Slip] Alive:15/16 | Slip:0.05348 | Torque:4.455 Nm (+2.955)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(+0.07898, -0.00000, +0.00462) | OrthoErr=0.0e+00
[Tick 120 | EVENT 3: Fault + 2nd Slip] Alive:15/16 | Slip:0.01111 | Torque:4.382 Nm (+2.882)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(+0.01445, -0.00000, +0.00353) | OrthoErr=0.0e+00
[Tick 125 | EVENT 3: Fault + 2nd Slip] Alive:15/16 | Slip:0.00321 | Torque:4.311 Nm (+2.811)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.05541, +0.00000, +0.00195) | OrthoErr=3.9e-34
[Tick 130 | Post-Fault Recovery Hold ] Alive:15/16 | Slip:0.00341 | Torque:4.241 Nm (+2.741)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.09233, +0.00000, -0.00024) | OrthoErr=7.7e-34
[Tick 135 | Post-Fault Recovery Hold ] Alive:15/16 | Slip:0.04166 | Torque:4.173 Nm (+2.673)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.09398, +0.00000, -0.00231) | OrthoErr=0.0e+00
[Tick 140 | Post-Fault Recovery Hold ] Alive:15/16 | Slip:0.14775 | Torque:4.372 Nm (+2.872)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.06057, +0.00000, -0.00351) | OrthoErr=7.7e-34
[Tick 145 | Post-Fault Recovery Hold ] Alive:15/16 | Slip:0.04492 | Torque:4.301 Nm (+2.801)
   └─ WatchCell(#5) Reroute:ACTIVE | 3D Curl=(-0.00459, +0.00000, -0.00336) | OrthoErr=0.0e+00
----------------------------------------------------------------------------------------
 [CLOSED-LOOP WCET] 100,000 Ticks (16-Ch 3D Mesh + Slip Torque Control)
 -> Avg Full-Loop Latency : 770.49 ns / tick (1 kHz Budget Usage: 0.0770 %)
 -> Anti-DCE Sink         : 150546.328491
========================================================================================
```

### Multi-Finger (80-Ch) Dexterous Hand & Orchestrator Benchmark (`multi_finger_demo.c`)

Scales the kernel across **5 independent 16-channel finger clusters (80 total 3D tactile nodes)** coordinated by a non-invasive **Hand Orchestrator** with configurable cooperative scaling bounds (`coop_gain_per_ch`, `coop_max_ratio`). When the Middle finger suffers a simultaneous 3-channel EMP fault (`77/80` active channels), the orchestrator automatically boosts the cooperative assist ratio (`CoOp: x1.045`) across healthy fingers to prevent object drop—executing the entire 80-channel closed-loop pipeline in **~7.67 µs (`0.767%` of the 1 kHz budget)**.

```bash
gcc -O3 -Wall multi_finger_demo.c -lm -o multi_finger_bench && ./multi_finger_bench
```

#### 80-Channel Multi-Finger Terminal Output

```text
==============================================================================================
 [5-FINGER (80-CH) DEXTEROUS HAND] Multi-Cluster 3D Spinal Kernel & Orchestrator Verification
==============================================================================================
[Tick 015 | Balanced 5-Finger Grip] Alive:80/80 | MaxSlip: 0.000 | CoOp:x1.000 | HandTorque: 7.300 Nm
   └─ Per-Finger Torque: Thumb =2.20Nm(16/16) | Index =1.50Nm(16/16) | Middle=1.50Nm(16/16) | Ring  =1.20Nm(16/16) | Pinky =0.90Nm(16/16)
[Tick 031 | EVENT 1: Global Slip  ] Alive:80/80 | MaxSlip:37.733 | CoOp:x1.000 | HandTorque:21.800 Nm
   └─ Per-Finger Torque: Thumb =6.00Nm(16/16) | Index =4.50Nm(16/16) | Middle=4.50Nm(16/16) | Ring  =3.80Nm(16/16) | Pinky =3.00Nm(16/16)
[Tick 070 | EVENT 2: Middle Fault ] Alive:80/80 | MaxSlip: 0.000 | CoOp:x1.000 | HandTorque:20.750 Nm
   └─ Per-Finger Torque: Thumb =5.72Nm(16/16) | Index =4.28Nm(16/16) | Middle=4.28Nm(16/16) | Ring  =3.61Nm(16/16) | Pinky =2.85Nm(16/16)
[Tick 081 | EVENT 2: Middle Fault ] Alive:77/80 | MaxSlip: 0.109 | CoOp:x1.045 | HandTorque:21.711 Nm
   └─ Per-Finger Torque: Thumb =6.00Nm(16/16) | Index =4.50Nm(16/16) | Middle=4.41Nm(13/16) | Ring  =3.80Nm(16/16) | Pinky =3.00Nm(16/16)
[Tick 101 | EVENT 3: Fault + Slip ] Alive:77/80 | MaxSlip: 0.084 | CoOp:x1.045 | HandTorque:21.348 Nm
   └─ Per-Finger Torque: Thumb =5.87Nm(16/16) | Index =4.39Nm(16/16) | Middle=4.47Nm(13/16) | Ring  =3.70Nm(16/16) | Pinky =2.92Nm(16/16)
[Tick 130 | Co-op Recovery Hold   ] Alive:77/80 | MaxSlip: 3.772 | CoOp:x1.045 | HandTorque:21.711 Nm
   └─ Per-Finger Torque: Thumb =6.00Nm(16/16) | Index =4.50Nm(16/16) | Middle=4.41Nm(13/16) | Ring  =3.80Nm(16/16) | Pinky =3.00Nm(16/16)
----------------------------------------------------------------------------------------------
 [80-CH MULTI-FINGER WCET] 100,000 Ticks (5 Fingers x 16-Ch + Orchestrator)
 -> Avg Full-Hand Latency : 7673.86 ns / tick (95.92 ns / 3D node)
 -> 1 kHz Budget Usage    : 0.7674 % (Budget: 1,000,000 ns)
 -> Anti-DCE Sink         : 2160566.306741
==============================================================================================
```


---

### Offline 3D Topology ROM Compiler (`generate_topo_rom.py`)

Pre-computes 6-neighbor Euclidean adjacency, inverse-square weights, and outward surface normals from raw `CSV` point clouds or standard `URDF` robot descriptions, emitting a zero-overhead `static const` C header for embedded deployment:

```bash
# 1) End-to-end self-test (synthetic 3D spherical cap -> normal estimation -> GCC C kernel check)
python3 generate_topo_rom.py --self-test

# 2) Generate ROM header from custom URDF or CSV sensor coordinates
python3 generate_topo_rom.py --urdf robotic_hand.urdf --link-filter tactile --out hand_topo_rom.h
```

#### Self-Test Verification Output

```text
[SELF-TEST] Running End-to-End 3D ROM Generation & C Kernel Integration Test...
[SUCCESS] Generated '/tmp/tmpjx8lpteg/generated_test_rom.h' with 12 3D tactile nodes (const ROM).
[C-VERIFY] Nodes=12 | MaxTangentOrthoErr=2.78e-17
[SELF-TEST] PASSED: Generated C ROM header compiles and preserves 3D tangent orthogonality.
```
---
### Bare-Metal Embedded MCU Porting (`examples/mcu_firmware_port.c`)

Provides a zero-RTOS firmware template engineered for **ARM Cortex-M4F/M7** and **RISC-V** microcontrollers. It combines lock-free ADC DMA ping-pong double buffering, a 1 kHz hardware timer ISR (`Priority 0`), hardware cycle profiling (`DWT_CYCCNT` / `rdcycle`), and deep-sleep power gating (`__WFI()`).

```bash
# 1) Host Software-in-the-Loop (SIL) DMA & 1 kHz Timer ISR Simulation
gcc -O3 -Wall -I. -DHOST_SIL_TEST examples/mcu_firmware_port.c -lm -o mcu_sil_test && ./mcu_sil_test

# 2) Bare-Metal ARM Cortex-M7 (Hard-Float FPU) Cross-Compilation
arm-none-eabi-gcc -O3 -Wall -Werror -I. -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard -c examples/mcu_firmware_port.c -o mcu_cortex_m7.o

# 3) Bare-Metal RISC-V RV64GC (Double-Precision FPU) Cross-Compilation
riscv64-unknown-elf-gcc -O3 -Wall -Werror -I. -march=rv64gc -mabi=lp64d -c examples/mcu_firmware_port.c -o mcu_riscv64.o

# 4) Compare Flash (.text) & Static SRAM (.data + .bss) Footprints
arm-none-eabi-size mcu_cortex_m7.o && riscv64-unknown-elf-size mcu_riscv64.o
```

#### Cross-Compile (ARM Cortex-M7 / RISC-V) & SIL Verification Output

```text
[MCU SIL TEST] Simulating Hardware DMA Ping-Pong & 1 kHz Timer ISR...
  Tick 10 | ReadyBank=0 | Alive=16/16 | Slip=0.0000 | Torque=1.816 Nm | PWM=1652/4095
  Tick 15 | ReadyBank=1 | Alive=16/16 | Slip=0.9134 | Torque=3.278 Nm | PWM=2982/4095
  Tick 16 | ReadyBank=0 | Alive=16/16 | Slip=0.9773 | Torque=4.500 Nm | PWM=4095/4095
  Tick 25 | ReadyBank=1 | Alive=16/16 | Slip=0.0095 | Torque=4.411 Nm | PWM=4014/4095
[MCU SIL TEST] PASSED: ISR & Ping-Pong DMA verified without OS dependencies.

   text    data     bss     dec     hex filename
   7304       8    1449    8761    2239 mcu_cortex_m7.o
   text    data     bss     dec     hex filename
   6950       8    1445    8403    20d3 mcu_riscv64.o
```

### Runtime VLA Gain Guard Unit Test (`test_gain_guards.c`)

Verifies IEEE-754 `NaN` rejection and upper/lower stability clamping (`decay_rate < 1.0`) for runtime adaptive material gains:

```bash
gcc -O3 -Wall test_gain_guards.c -lm -o test_gain_guards && ./test_gain_guards
```

```text
========================================================================================
 [UNIT TEST] Runtime VLA Gain Guard & Stability Bounds Verification
========================================================================================
[PASS] 1. Valid VLA Preset Applied    -> Thresh=0.0800 | Gain=1.1000 | Decay=0.9900
[PASS] 2. IEEE-754 NaN Rejected       -> State Preserved (Thresh=0.0800, Decay=0.9900)
[PASS] 3. Upper Bound & Decay Clamped -> Thresh=10.0000 | Gain=10.0000 | Decay=0.9999 (< 1.0)
[PASS] 4. Lower Bound Clamped         -> Thresh=0.0001 | Gain=0.0000 | Decay=0.0000
----------------------------------------------------------------------------------------
 [RESULT] ALL 4 VLA GAIN GUARD TESTS PASSED
========================================================================================
```

### Zero-Copy Python / PyTorch VLA Bridge (`examples/zero_copy_bridge.cpp`)

Exposes static C tactile buffers to high-level Python AI planners and RL simulators via `pybind11` read-only NumPy array views with zero `memcpy` overhead, executing the full 3-tier spinal reflex pipeline (`step_full_pipeline`) and episode resets (`reset`) in-place:

```bash
# 1) Build pybind11 shared extension module
g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) \
    examples/zero_copy_bridge.cpp -o zc_bridge.so

# 2) Run zero-copy pointer identity, read-only flag & 3-tier RL pipeline verification
PYTHONPATH=. python3 examples/test_zero_copy_bridge.py
```

```text
========================================================================================
 [BRIDGE TEST] Zero-Copy NumPy/PyTorch View & VLA Safety Guard Verification
========================================================================================
[PASS] 1. Zero-Copy Memory Address Verified : 0x7e5a2ea8cae0 | Ch0=5.9341
[PASS] 2. Read-Only Protection Verified      : Python write blocked
[PASS] 3. VLA Gain Guard Verified          : Thresh=10.0, Gain=10.0, Decay=0.9999
[PASS] 4. Full 3-Tier RL Pipeline Verified : Torque=1.500 Nm | Alive=16/16
[PASS] 5. In-Place Reset Verified           : Addr=0x7e5a2ea8cae0 | Ch0=0.0000
----------------------------------------------------------------------------------------
 [RESULT] ALL ZERO-COPY BRIDGE TESTS PASSED
========================================================================================
```


### Dual-Rate Gymnasium RL Environment (`examples/gym_tactile_env.py`)

Wraps the 1 kHz bare-metal C spinal reflex kernel inside a 50 Hz `Gymnasium` environment (`20 substeps` per RL step) using persistent zero-copy views and in-place episode resets (`zc_bridge.reset()`):

```bash
PYTHONPATH=. python3 examples/gym_tactile_env.py
```

```text
====================================================================================
 [GYM ENV TEST] TactileSpinalEnv & Zero-Copy C Kernel Integration Check
====================================================================================
[PASS] 1. Gymnasium check_env() API Compliance Verified
[PASS] 2. Zero-Copy Pointer & Read-Only Lock Preserved (Addr: 0x7f5d9af19ae0)
  Step 05 | Alive: 16/16 | Slip: 0.7937 | Torque: 4.237 Nm | Reward: -1.485
  Step 11 | Alive: 16/16 | Slip: 0.0782 | Torque: 3.972 Nm | Reward: +0.055
  Step 20 | Alive: 16/16 | Slip: 0.0277 | Torque: 2.516 Nm | Reward: +0.628
  Step 26 | Alive: 15/16 | Slip: 0.1240 | Torque: 2.127 Nm | Reward: +0.526
[PASS] 3. Closed-Loop Slip Reflex & Apoptosis Fault Isolation Verified
------------------------------------------------------------------------------------
 [RESULT] ALL GYMNASIUM INTEGRATION TESTS PASSED
====================================================================================
```

### Fast RL Policy Optimization Demo (`examples/train_ppo_demo.py`)

Trains a lightweight `Stable-Baselines3` PPO agent (`15,360` RL steps = `307,200` C kernel ticks in **~20s** on CPU) to dynamically tune runtime VLA material gains while delegating fast slip reflex stabilization to the 1 kHz C kernel:

```bash
pip install -q gymnasium stable-baselines3
PYTHONPATH=.:examples python3 examples/train_ppo_demo.py
```

```text
========================================================================================
 [RL DEMO] Fast PPO Policy Optimization over 1 kHz Bare-Metal C Spinal Kernel
========================================================================================
[BASELINE] Fixed Nominal Gains -> Mean Return: -539.214 | Avg Slip: 7.1242 | Avg Torque: 2.050 Nm
----------------------------------------------------------------------------------------
[TRAINING] Completed 15,360 RL steps (307,200 C kernel ticks) in 20.35 s
 -> Closed-Loop Throughput : 755 RL steps/s | 15,092 C kernel ticks/s
----------------------------------------------------------------------------------------
[TRAINED ] Adaptive PPO Policy -> Mean Return: -537.660 | Avg Slip: 7.1242 | Avg Torque: 1.525 Nm

[TRAJECTORY] Learned Policy Adaptive Action Trace (Single Episode):
  Step 05 | Alive: 16/16 | VLA(Base=0.50Nm, Thresh=0.08, Gain=3.04) | OutTorque=4.500Nm | Slip=1.1789
  Step 11 | Alive: 16/16 | VLA(Base=2.82Nm, Thresh=0.50, Gain=1.75) | OutTorque=4.259Nm | Slip=0.1251
  Step 20 | Alive: 16/16 | VLA(Base=0.67Nm, Thresh=0.21, Gain=3.04) | OutTorque=0.676Nm | Slip=0.0290
  Step 26 | Alive: 15/16 | VLA(Base=0.68Nm, Thresh=0.50, Gain=3.06) | OutTorque=0.677Nm | Slip=0.1252
========================================================================================
```

### Material-Adaptive VLA Conditioning Demo (`examples/train_material_ppo.py`)

Trains a single PPO policy conditioned on high-level material context (`0: Fragile Glass` vs. `1: Heavy Tool`) over 25,600 RL steps (`512,000` C kernel ticks). The agent learns to attenuate base torque and reflex gain for delicate glassware (`PeakTorque = 2.024 Nm < 2.60 Nm`) while boosting gain nearly 4× for heavy tools (`PeakTorque = 4.500 Nm`), preventing both crushing and dropping across slip and sensor-fault events:

```bash
PYTHONPATH=.:examples python3 examples/train_material_ppo.py
```

```text
========================================================================================
 [PPO TRAINING] Material-Adaptive Gain Optimization on Zero-Copy C Spinal Kernel
========================================================================================
Completed 25,600 RL steps (512,000 C kernel ticks) in 48.15 s

----------------------------------------------------------------------------------------
 [EVALUATION] Learned Policy Comparison: Fragile Glass vs. Heavy Tool
----------------------------------------------------------------------------------------
[CASE 1: Fragile Glass (Crush Limit: 2.60 Nm)] (Survived 45/45 steps)
  - Learned Avg Gains : BaseTorque=0.58 Nm | Thresh=0.375 | Gain=0.07 | Decay=0.9629
  - Kernel Telemetry  : PeakTorque=2.024 Nm | PeakSlip=60.0169 | Crushed=False | Dropped=False
[CASE 2: Heavy Tool    (Crush Limit: 4.55 Nm)] (Survived 45/45 steps)
  - Learned Avg Gains : BaseTorque=1.02 Nm | Thresh=0.369 | Gain=0.27 | Decay=0.9662
  - Kernel Telemetry  : PeakTorque=4.500 Nm | PeakSlip=19.8602 | Crushed=False | Dropped=False
========================================================================================
```

### `examples/test_gravity_slip.c` Output

```text

=== Production Kernel (fluxmesh_slip_torque.h) + Nonlinear Plant Sweep ===
[PROD-KERNEL] mu=0.20 | k=   800 | PeakTrq=4.50Nm | Slip=  9.5mm | Crush=33.03/ 34.9mm -> [PASS (STABLE)]
[PROD-KERNEL] mu=0.20 | k=  5000 | PeakTrq=4.50Nm | Slip=  4.1mm | Crush= 7.81/  5.6mm -> [WARN (CRUSHED)]
[PROD-KERNEL] mu=0.20 | k= 18000 | PeakTrq=4.50Nm | Slip=  5.6mm | Crush= 2.75/  1.6mm -> [WARN (CRUSHED)]
[PROD-KERNEL] mu=0.35 | k=   800 | PeakTrq=2.70Nm | Slip=  1.0mm | Crush=20.85/ 20.0mm -> [WARN (CRUSHED)]
[PROD-KERNEL] mu=0.35 | k=  5000 | PeakTrq=2.49Nm | Slip=  1.7mm | Crush= 4.75/  3.2mm -> [WARN (CRUSHED)]
[PROD-KERNEL] mu=0.35 | k= 18000 | PeakTrq=1.86Nm | Slip=  2.8mm | Crush= 1.21/  1.0mm -> [WARN (CRUSHED)]
[PROD-KERNEL] mu=0.55 | k=   800 | PeakTrq=0.45Nm | Slip=  0.0mm | Crush=14.06/ 16.0mm -> [PASS (STABLE)]
[PROD-KERNEL] mu=0.55 | k=  5000 | PeakTrq=0.45Nm | Slip=  0.0mm | Crush= 2.25/  3.0mm -> [PASS (STABLE)]
[PROD-KERNEL] mu=0.55 | k= 18000 | PeakTrq=0.45Nm | Slip=  0.0mm | Crush= 0.62/  1.0mm -> [PASS (STABLE)]
  
```
---



## 5. Mathematical Foundations

For full algebraic derivations, numerical stability bounds, and vector orthogonality proofs ($\vec{n} \cdot \vec{V}_{\text{curl}} = 0$), see **[docs/DERIVATION.md](docs/DERIVATION.md)**.

---

## License

Distributed under the **GNU General Public License v3.0 (GPLv3)**.
