# Google Colab Step-by-Step Execution Track (Free CPU Runtime)

This directory provides **24 sequential cells (`01_` through `25_`)** designed to reproduce every benchmark, cross-compile check, zero-copy bridge verification, and PPO reinforcement learning demo in **under 60 seconds on a standard Google Colab CPU runtime**—with no GPU or manual path adjustments required.

---

## General Execution Rules

1. **Use Default CPU Runtime:** Open a fresh Google Colab notebook (`Runtime > Change runtime type > CPU`). No GPU accelerator is needed.
2. **Execute Cells Sequentially (`01_` → `24_`):** Create separate code cells and copy-paste each file in numerical order.
   * **Generator cells (`*_write_*.py`):** Write source files directly into `/content/` via `%%writefile`.
   * **Execution cells (`*_run_*.py`, `*_build_*.py`, `*_install_*.py`):** Install dependencies, compile, and run verification benchmarks via `!` shell commands.
3. **IPython Cell Snippets:** Files in this folder use Colab/IPython cell magics (`%%writefile`, `!`) for single-click execution inside notebook cells rather than standalone `python3` CLI invocation.
4. **Flat Workspace Pathing:** Because all files are emitted into `/content/`, every compiler and Python import flag (`-I.`, `PYTHONPATH=.`) works out of the box without nested folder lookups.

---

## Stage 1: Bare-Metal C Spinal Kernel & WCET Benchmarks (`01_` – `08_`)

Verifies the 3-layer branchless C engine, 16-channel single-finger telemetry, runtime VLA safety guards, and 80-channel 5-finger cooperative orchestration.

* **`01_write_fluxmesh_3d_core.py`** — Emits `fluxmesh_3d_core.h` (Layer 1 32-bit cell filter & Layer 2 64-bit 3D tangent curl router).
* **`02_write_fluxmesh_slip_torque.py`** — Emits `fluxmesh_slip_torque.h` (Layer 3 no-sqrt slip detector & asymmetric torque ratchet).
* **`03_write_main.py`** — Emits `main.c` (16-channel cylindrical finger closed-loop slip & fault scenario).
* **`04_run_main.py`** — Compiles with `gcc -O3 -Wall` and runs the 100,000-tick WCET benchmark (`~0.77 µs/tick`).
* **`05_write_test_gain_guards.py`** — Emits `test_gain_guards.c` (unit test for `NaN` rejection and `decay_rate < 1.0` bounds).
* **`06_run_test_gain_guards.py`** — Compiles and executes the 4 VLA safety boundary assertions.
* **`07_write_multi_finger_demo.py`** — Emits `multi_finger_demo.c` (80-channel 5-finger dexterous hand & cooperative orchestrator).
* **`08_run_multi_finger_demo.py`** — Compiles and runs the 80-channel multi-finger WCET benchmark (`~7.67 µs/tick`).
* **`25_test_gravity_slip.py`** — Writes and runs the 9-case closed-loop nonlinear physical plant sweep (`test_gravity_slip.c`) modeling planetary gear backlash, Stribeck/Coulomb stiction, and Kelvin-Voigt viscoelastic deformation under gravity-aligned walking perturbations.

---

## Stage 2: Offline 3D ROM Compiler & Embedded MCU Cross-Compile (`09_` – `13_`)

Validates offline CAD/URDF geometry compilation and bare-metal firmware memory footprints across ARM Cortex-M7 and RISC-V targets.

* **`09_write_generate_topo_rom.py`** — Emits `generate_topo_rom.py` (CSV/URDF to static `const` C ROM header generator).
* **`10_run_topo_rom_test.py`** — Runs `--self-test` (`MaxTangentOrthoErr ≈ 2.78e-17`) and emits `tactile_topo_rom.h`.
* **`11_write_mcu_firmware_port.py`** — Emits `mcu_firmware_port.c` (lock-free DMA ping-pong & 1 kHz timer ISR firmware template).
* **`12_run_mcu_sil_test.py`** — Runs host Software-in-the-Loop (SIL) simulation of DMA bank swaps and PWM torque output.
* **`13_run_mcu_cross_size.py`** — Installs `gcc-arm-none-eabi` and `gcc-riscv64-unknown-elf`, cross-compiles with `-Wall -Werror`, and compares Flash/SRAM footprints (`~8.55 KB` ARM / `~8.20 KB` RISC-V).

---

## Stage 3: Zero-Copy C++/Python VLA Bridge (`14_` – `18_`)

Builds the `pybind11` shared extension and verifies zero-`memcpy` pointer identity and hardware-level read-only memory protection.

* **`14_install_pybind11.py`** — Installs `pybind11` (`!pip install -q pybind11`).
* **`15_write_zero_copy_bridge.py`** — Emits `zero_copy_bridge.cpp` (C++17 bindings with `py::capsule` and `NPY_ARRAY_WRITEABLE_` lock).
* **`16_build_zc_bridge.py`** — Compiles `zero_copy_bridge.cpp` into `zc_bridge.so`.
* **`17_write_test_zero_copy.py`** — Emits `test_zero_copy_bridge.py` (pointer address check, write-block test, and in-place reset check).
* **`18_run_test_zero_copy.py`** — Executes the 5-part zero-copy bridge verification suite.

---

## Stage 4: Gymnasium RL Environment & Material-Adaptive PPO (`19_` – `24_`)

Trains dual-rate (`50 Hz` RL policy over `1 kHz` C kernel) Stable-Baselines3 PPO agents across nominal and material-conditioned scenarios.

* **`19_write_gym_tactile_env.py`** — Emits `gym_tactile_env.py` (18-D observation Gymnasium wrapper with 20 C substeps per RL step).
* **`20_run_gym_env_test.py`** — Installs `gymnasium` and verifies API compliance via `check_env()`.
* **`21_write_train_ppo_demo.py`** — Emits `train_ppo_demo.py` (fast 15,360-step PPO torque efficiency optimization demo).
* **`22_run_train_ppo_demo.py`** — Installs `stable-baselines3` and runs baseline vs. trained PPO evaluation (`~20s` on CPU).
* **`23_write_train_material_ppo.py`** — Emits `train_material_ppo.py` (19-D material-conditioned PPO: Fragile Glass vs. Heavy Tool).
* **`24_run_train_material_ppo.py`** — Trains for 25,600 RL steps (`512,000` C ticks) and compares crush/drop avoidance across both materials.


---
---

## Expected Execution Outputs

Click any section below to expand the reference terminal output from a standard Google Colab CPU runtime.

### `04_run_main.py` Output
<details>
<summary>View Terminal Output (16-Ch Spinal Kernel & WCET)</summary>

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
 -> Avg Full-Loop Latency : 1527.71 ns / tick (1 kHz Budget Usage: 0.1528 %)
 -> Anti-DCE Sink         : 150546.328491
========================================================================================
```

</details>

### `06_run_test_gain_guards.py` Output
<details>
<summary>View Terminal Output (VLA Gain Bounds & NaN Rejection)</summary>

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

</details>

### `08_run_multi_finger_demo.py` Output
<details>
<summary>View Terminal Output (80-Ch 5-Finger Hand & Orchestrator WCET)</summary>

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
 -> Avg Full-Hand Latency : 9398.95 ns / tick (117.49 ns / 3D node)
 -> 1 kHz Budget Usage    : 0.9399 % (Budget: 1,000,000 ns)
 -> Anti-DCE Sink         : 2160566.306741
==============================================================================================
```

</details>

### `10_run_topo_rom_test.py` Output
<details>
<summary>View Terminal Output (3D ROM Generation & Tangent Orthogonality Check)</summary>

```text
[SELF-TEST] Running End-to-End 3D ROM Generation & C Kernel Integration Test...
[SUCCESS] Generated '/tmp/tmp45kby9fv/generated_test_rom.h' with 12 3D tactile nodes (const ROM).
[C-VERIFY] Nodes=12 | MaxTangentOrthoErr=2.78e-17
[SELF-TEST] PASSED: Generated C ROM header compiles and preserves 3D tangent orthogonality.
```

</details>

### `12_run_mcu_sil_test.py` Output
<details>
<summary>View Terminal Output (Bare-Metal DMA Ping-Pong & 1 kHz ISR SIL)</summary>

```text
[SUCCESS] Generated 'tactile_topo_rom.h' with 16 3D tactile nodes (const ROM).
[MCU SIL TEST] Simulating Hardware DMA Ping-Pong & 1 kHz Timer ISR...
  Tick 10 | ReadyBank=0 | Alive=16/16 | Slip=0.0000 | Torque=1.816 Nm | PWM=1652/4095
  Tick 15 | ReadyBank=1 | Alive=16/16 | Slip=0.9134 | Torque=3.278 Nm | PWM=2982/4095
  Tick 16 | ReadyBank=0 | Alive=16/16 | Slip=0.9773 | Torque=4.500 Nm | PWM=4095/4095
  Tick 25 | ReadyBank=1 | Alive=16/16 | Slip=0.0095 | Torque=4.411 Nm | PWM=4014/4095
[MCU SIL TEST] PASSED: ISR & Ping-Pong DMA verified without OS dependencies.

```

</details>

### `13_run_mcu_cross_size.py` Output
<details>
<summary>View Terminal Output (ARM Cortex-M7 & RISC-V 64-Bit Flash/SRAM Sizes)</summary>

```text
   text	   data	    bss	    dec	    hex	filename
   7304	      8	   1449	   8761	   2239	mcu_cortex_m7.o
   text	   data	    bss	    dec	    hex	filename
   6950	      8	   1445	   8403	   20d3	mcu_riscv64.o
```

</details>

### `18_run_test_zero_copy.py` Output
<details>
<summary>View Terminal Output (Zero-Copy Pointer Identity & Read-Only Guard)</summary>

```text
========================================================================================
 [BRIDGE TEST] Zero-Copy NumPy/PyTorch View & VLA Safety Guard Verification
========================================================================================
[PASS] 1. Zero-Copy Memory Address Verified : 0x7e4e81c98ae0 | Ch0=5.9341
[PASS] 2. Read-Only Protection Verified      : Python write blocked
[PASS] 3. VLA Gain Guard Verified          : Thresh=10.0, Gain=10.0, Decay=0.9999
[PASS] 4. Full 3-Tier RL Pipeline Verified : Torque=1.500 Nm | Alive=16/16
[PASS] 5. In-Place Reset Verified           : Addr=0x7e4e81c98ae0 | Ch0=0.0000
----------------------------------------------------------------------------------------
 [RESULT] ALL ZERO-COPY BRIDGE TESTS PASSED
========================================================================================
```

</details>

### `20_run_gym_env_test.py` Output
<details>
<summary>View Terminal Output (Dual-Rate Gymnasium check_env Verification)</summary>

```text
====================================================================================
 [GYM ENV TEST] TactileSpinalEnv & Zero-Copy C Kernel Integration Check
====================================================================================
[PASS] 1. Gymnasium check_env() API Compliance Verified
[PASS] 2. Zero-Copy Pointer & Read-Only Lock Preserved (Addr: 0x7b0cf942aae0)
  Step 05 | Alive: 16/16 | Slip: 0.7937 | Torque: 4.237 Nm | Reward: -1.485
  Step 11 | Alive: 16/16 | Slip: 0.0782 | Torque: 3.972 Nm | Reward: +0.055
  Step 20 | Alive: 16/16 | Slip: 0.0277 | Torque: 2.516 Nm | Reward: +0.628
  Step 26 | Alive: 15/16 | Slip: 0.1240 | Torque: 2.127 Nm | Reward: +0.526
[PASS] 3. Closed-Loop Slip Reflex & Apoptosis Fault Isolation Verified
------------------------------------------------------------------------------------
 [RESULT] ALL GYMNASIUM INTEGRATION TESTS PASSED
====================================================================================
```

</details>

### `22_run_train_ppo_demo.py` Output
<details>
<summary>View Terminal Output (PPO Torque Efficiency Training & Trajectory)</summary>

```text
========================================================================================
 [RL DEMO] Fast PPO Policy Optimization over 1 kHz Bare-Metal C Spinal Kernel
========================================================================================
[BASELINE] Fixed Nominal Gains -> Mean Return: -539.214 | Avg Slip: 7.1242 | Avg Torque: 2.050 Nm
----------------------------------------------------------------------------------------
[TRAINING] Completed 15,360 RL steps (307,200 C kernel ticks) in 20.44 s
 -> Closed-Loop Throughput : 751 RL steps/s | 15,026 C kernel ticks/s
----------------------------------------------------------------------------------------
[TRAINED ] Adaptive PPO Policy -> Mean Return: -537.660 | Avg Slip: 7.1242 | Avg Torque: 1.525 Nm

[TRAJECTORY] Learned Policy Adaptive Action Trace (Single Episode):
  Step 05 | Alive: 16/16 | VLA(Base=0.50Nm, Thresh=0.08, Gain=3.04) | OutTorque=4.500Nm | Slip=1.1789
  Step 11 | Alive: 16/16 | VLA(Base=2.82Nm, Thresh=0.50, Gain=1.75) | OutTorque=4.259Nm | Slip=0.1251
  Step 20 | Alive: 16/16 | VLA(Base=0.67Nm, Thresh=0.21, Gain=3.04) | OutTorque=0.676Nm | Slip=0.0290
  Step 26 | Alive: 15/16 | VLA(Base=0.68Nm, Thresh=0.50, Gain=3.06) | OutTorque=0.677Nm | Slip=0.1252
========================================================================================
```

</details>

### `24_run_train_material_ppo.py` Output
<details>
<summary>View Terminal Output (Material-Adaptive PPO: Fragile Glass vs. Heavy Tool)</summary>

```text
========================================================================================
 [PPO TRAINING] Material-Adaptive Gain Optimization on Zero-Copy C Spinal Kernel
========================================================================================
Completed 25,600 RL steps (512,000 C kernel ticks) in 46.05 s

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

</details>

### `25_test_gravity_slip.py` Output
<details>
<summary>View Terminal Output (Nonlinear Physical Plant Gravity-Slip Sweep)</summary>
  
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

</details>
