# Google Colab Step-by-Step Execution Track (Free CPU Runtime)

This directory provides **24 sequential cells (`01_` through `24_`)** designed to reproduce every benchmark, cross-compile check, zero-copy bridge verification, and PPO reinforcement learning demo in **under 60 seconds on a standard Google Colab CPU runtime**—with no GPU or manual path adjustments required.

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

