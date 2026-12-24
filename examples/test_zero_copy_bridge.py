# %%writefile test_zero_copy_bridge.py

"""
test_zero_copy_bridge.py
End-to-end verification script for the Zero-Copy, Read-Only Python/PyTorch VLA Bridge.

Usage:
  1. Compile the shared extension module in the repository root:
     g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) \
         examples/zero_copy_bridge.cpp -o zc_bridge.so
  2. Run verification:
     PYTHONPATH=. python3 examples/test_zero_copy_bridge.py
"""

import numpy as np
import zc_bridge


def main() -> None:
    print("========================================================================================")
    print(" [BRIDGE TEST] Zero-Copy NumPy/PyTorch View & VLA Safety Guard Verification")
    print("========================================================================================")

    view1 = zc_bridge.get_tactile_view()
    zc_bridge.step_sim(15.0)
    view2 = zc_bridge.get_tactile_view()

    # 1. Verify true zero-copy pointer identity and immediate in-place updates
    ptr1 = view1.__array_interface__["data"][0]
    ptr2 = view2.__array_interface__["data"][0]
    assert ptr1 == ptr2, "Memory addresses differ; unexpected copy occurred!"
    assert view1[0] > 0.0 and view1[0] == view2[0], "In-place C buffer update failed!"
    print(f"[PASS] 1. Zero-Copy Memory Address Verified : 0x{ptr1:x} | Ch0={view1[0]:.4f}")

    # 2. Verify read-only memory protection against Python-side mutation
    try:
        view1[0] = 999.0
        raise AssertionError("Expected ValueError on write to read-only C buffer!")
    except ValueError:
        print("[PASS] 2. Read-Only Protection Verified      : Python write blocked")

    # 3. Verify VLA runtime gain guards (IEEE-754 NaN rejection & decay_rate < 1.0 clamping)
    assert zc_bridge.set_vla_gains(0.08, 1.2, 0.99) is True
    assert zc_bridge.set_vla_gains(float("nan"), 2.0, 0.99) is False
    zc_bridge.set_vla_gains(50.0, 99.0, 1.50)

    thresh, gain, decay = zc_bridge.get_active_gains()
    assert decay == 0.9999 and decay < 1.0, "Exponential decay stability bound violated!"
    print(f"[PASS] 3. VLA Gain Guard Verified          : Thresh={thresh}, Gain={gain}, Decay={decay}")

    # 4. Verify full 3-tier pipeline execution from zero-copy NumPy simulator array
    sim_pressures = np.linspace(10.0, 18.0, 16, dtype=np.float32)
    safe_torque, slip_score, alive_cnt = zc_bridge.step_full_pipeline(sim_pressures, 1.50)
    assert 0.0 <= safe_torque <= 4.50 and alive_cnt == 16
    print(f"[PASS] 4. Full 3-Tier RL Pipeline Verified : Torque={safe_torque:.3f} Nm | Alive={alive_cnt}/16")

    # 5. Verify in-place state reset preserves zero-copy pointer identity
    zc_bridge.reset()
    ptr_reset = zc_bridge.get_tactile_view().__array_interface__["data"][0]
    assert ptr_reset == ptr1 and np.all(view1 == 0.0)
    print(f"[PASS] 5. In-Place Reset Verified           : Addr=0x{ptr_reset:x} | Ch0={view1[0]:.4f}")

    print("----------------------------------------------------------------------------------------")
    print(" [RESULT] ALL ZERO-COPY BRIDGE TESTS PASSED")
    print("========================================================================================")




if __name__ == "__main__":
    main()


# !g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) zero_copy_bridge.cpp -o zc_bridge.so
# !PYTHONPATH=. python3 test_zero_copy_bridge.py
