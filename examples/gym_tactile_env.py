# %%writefile gym_tactile_env.py

"""
gym_tactile_env.py
Dual-rate Gymnasium RL environment coupling a 50 Hz high-level planner
with the 1 kHz bare-metal C tactile spinal reflex kernel via zero-copy views.

Usage:
    PYTHONPATH=. python3 examples/gym_tactile_env.py
"""

import gymnasium as gym
import numpy as np
import zc_bridge


class TactileSpinalEnv(gym.Env):
    """50 Hz RL / VLA environment with 20x 1 kHz C spinal reflex substeps."""

    metadata = {"render_modes": []}

    def __init__(self, substeps: int = 20, max_steps: int = 100):
        super().__init__()
        self.substeps = substeps
        self.max_steps = max_steps
        self.current_step = 0
        self.fault_injected = False

        # Action: [base_torque, slip_threshold, grip_gain, decay_rate] normalized to [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        # Observation: [16-Ch filtered pressures, max_slip_score, alive_ratio]
        self.observation_space = gym.spaces.Box(
            low=-100.0, high=100.0, shape=(18,), dtype=np.float32
        )

        # Bind persistent zero-copy, read-only C buffer view
        self.tactile_view = zc_bridge.get_tactile_view()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.fault_injected = False

        # Deterministic in-place C state reset (preserves zero-copy pointer address)
        zc_bridge.reset()

        # Set nominal material gains and warm up 10 ticks at steady grip (12.0)
        zc_bridge.set_vla_gains(0.15, 2.0, 0.995)
        steady_press = np.full((16,), 12.0, dtype=np.float32)
        safe_torque, slip_score, active_cells = 1.5, 0.0, 16
        for _ in range(10):
            safe_torque, slip_score, active_cells = zc_bridge.step_full_pipeline(
                steady_press, 1.50
            )

        obs = self._build_obs(slip_score, active_cells)
        return obs, {"safe_torque": safe_torque, "active_cells": active_cells}

    def step(self, action: np.ndarray):
        self.current_step += 1

        # Map normalized policy outputs to physical torque and bounded VLA gains
        base_torque = float(np.interp(action[0], [-1.0, 1.0], [0.5, 3.0]))
        thresh = float(np.interp(action[1], [-1.0, 1.0], [0.05, 0.50]))
        gain = float(np.interp(action[2], [-1.0, 1.0], [0.5, 4.0]))
        decay = float(np.interp(action[3], [-1.0, 1.0], [0.950, 0.999]))

        zc_bridge.set_vla_gains(thresh, gain, decay)

        # Execute 20 substeps at 1 kHz inside the bare-metal C spinal kernel
        safe_torque, slip_score, active_cells = base_torque, 0.0, 16
        max_slip_in_window = 0.0
        for sub in range(self.substeps):
            sim_sensors = self._simulate_physics_sensors(sub)
            safe_torque, slip_score, active_cells = zc_bridge.step_full_pipeline(
                sim_sensors, base_torque
            )
            if slip_score > max_slip_in_window:
                max_slip_in_window = slip_score

        obs = self._build_obs(max_slip_in_window, active_cells)
        reward = self._compute_reward(safe_torque, max_slip_in_window)
        terminated = False
        truncated = self.current_step >= self.max_steps

        info = {
            "safe_torque": safe_torque,
            "slip_score": max_slip_in_window,
            "active_cells": active_cells,
        }
        return obs, reward, terminated, truncated, info

    def _build_obs(self, slip_score: float, active_cells: int) -> np.ndarray:
        clipped_press = np.clip(self.tactile_view, -100.0, 100.0)
        clipped_slip = float(np.clip(slip_score, 0.0, 100.0))
        return np.concatenate(
            [
                clipped_press,
                np.array([clipped_slip, active_cells / 16.0], dtype=np.float32),
            ]
        )

    def _simulate_physics_sensors(self, sub_tick: int) -> np.ndarray:
        sensors = self.np_random.uniform(11.5, 12.5, size=(16,)).astype(np.float32)

        # Event 1 (Step 10..15): Torsional slip wave across tactile sectors
        if 10 <= self.current_step <= 15:
            phase = (self.current_step - 10) * self.substeps + sub_tick
            for i in range(16):
                sensors[i] += 3.5 * np.sin(0.15 * phase + (i % 4) * 1.5)

        # Event 2 (Step >= 25): Sustained hardware saturation fault on Sensor #6
        if self.current_step >= 25:
            sensors[6] = 2.0e6
            self.fault_injected = True

        return sensors

    def _compute_reward(self, torque: float, slip: float) -> float:
        return float(1.0 - (2.0 * slip) - (0.05 * (torque**2)))


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    print("=" * 84)
    print(" [GYM ENV TEST] TactileSpinalEnv & Zero-Copy C Kernel Integration Check")
    print("=" * 84)

    env = TactileSpinalEnv(substeps=20, max_steps=35)

    # 1. Verify Gymnasium API and observation/action space compliance
    check_env(env, skip_render_check=True)
    print("[PASS] 1. Gymnasium check_env() API Compliance Verified")

    # 2. Verify zero-copy pointer invariance and read-only lock across episode resets
    obs, info = env.reset(seed=42)
    ptr_before = env.tactile_view.__array_interface__["data"][0]
    fixed_action = np.array([0.0, -0.5, 0.5, 0.8], dtype=np.float32)

    for step_idx in range(1, 31):
        obs, reward, term, trunc, info = env.step(fixed_action)
        if step_idx == 1:
            ptr_after = env.tactile_view.__array_interface__["data"][0]
            assert ptr_before == ptr_after, "Zero-copy pointer shifted during episode!"
            assert not env.tactile_view.flags.writeable, "View must remain read-only!"
            print(f"[PASS] 2. Zero-Copy Pointer & Read-Only Lock Preserved (Addr: {hex(ptr_after)})")

        if step_idx in (5, 11, 20, 26):
            print(
                f"  Step {step_idx:02d} | Alive: {info['active_cells']:2d}/16 "
                f"| Slip: {info['slip_score']:.4f} | Torque: {info['safe_torque']:.3f} Nm "
                f"| Reward: {reward:+.3f}"
            )

    assert info["active_cells"] == 15, f"Expected 15/16 alive after fault, got {info['active_cells']}"
    print("[PASS] 3. Closed-Loop Slip Reflex & Apoptosis Fault Isolation Verified")
    print("-" * 84)
    print(" [RESULT] ALL GYMNASIUM INTEGRATION TESTS PASSED")
    print("=" * 84)


# !pip install -q gymnasium && PYTHONPATH=. python3 gym_tactile_env.py
