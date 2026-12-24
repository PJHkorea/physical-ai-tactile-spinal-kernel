# %%writefile train_material_ppo.py

"""
train_material_ppo.py
Trains a Stable-Baselines3 PPO agent to adapt spinal kernel parameters
(base_torque, slip_threshold, grip_gain, decay_rate) conditioned on
high-level VLA material context (0: Fragile Glass vs. 1: Heavy Tool).

Usage:
    pip install -q stable-baselines3 gymnasium
    PYTHONPATH=.:examples python3 examples/train_material_ppo.py
"""

import os
import sys
import time
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import zc_bridge

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from gym_tactile_env import TactileSpinalEnv


class MaterialAdaptiveTactileEnv(TactileSpinalEnv):
    """Extends TactileSpinalEnv with discrete VLA material conditioning (0: Glass, 1: Tool)."""

    def __init__(self, substeps: int = 20, max_steps: int = 45, fixed_material: int | None = None):
        super().__init__(substeps=substeps, max_steps=max_steps)
        self.fixed_material = fixed_material
        self.material_id = 0  # 0: Fragile Glass, 1: Heavy Tool

        # Observation: [16-Ch filtered pressures, max_slip, alive_ratio, material_id] (19-D)
        self.observation_space = gym.spaces.Box(
            low=-100.0, high=100.0, shape=(19,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)

        if self.fixed_material is not None:
            self.material_id = self.fixed_material
        else:
            self.material_id = int(self.np_random.integers(0, 2))

        super().reset(seed=seed, options=options)

        # Warm up C kernel for 25 ticks (half-period of 20 Hz filter at 1 kHz)
        # to align quadrature filter phase before RL episode begins
        zc_bridge.reset()
        zc_bridge.set_vla_gains(0.15, 2.0, 0.995)
        steady_press = self._base_contact_profile()

        safe_torque, slip_score, active_cells = 1.5, 0.0, 16
        for _ in range(25):
            safe_torque, slip_score, active_cells = zc_bridge.step_full_pipeline(
                steady_press, 1.50
            )

        obs_18 = self._build_obs(slip_score, active_cells)
        obs_19 = np.append(obs_18, np.float32(self.material_id))
        info = {
            "safe_torque": safe_torque,
            "max_torque": safe_torque,
            "slip_score": slip_score,
            "active_cells": active_cells,
            "material": "Fragile Glass" if self.material_id == 0 else "Heavy Tool",
        }
        return obs_19, info

    def step(self, action: np.ndarray):
        self.current_step += 1


        base_torque = float(np.interp(action[0], [-1.0, 1.0], [0.5, 3.0]))
        thresh = float(np.interp(action[1], [-1.0, 1.0], [0.05, 0.50]))
        # Quadratic gain mapping provides fine-grained sensitivity near zero for fragile objects
        norm_gain = float(np.clip((action[2] + 1.0) * 0.5, 0.0, 1.0))
        gain = 0.01 + 3.99 * (norm_gain ** 2)
        decay = float(np.interp(action[3], [-1.0, 1.0], [0.950, 0.999]))



        zc_bridge.set_vla_gains(thresh, gain, decay)

        safe_torque, slip_score, active_cells = base_torque, 0.0, 16
        max_slip_in_window = 0.0
        max_torque_in_window = 0.0

        for sub in range(self.substeps):
            sim_sensors = self._simulate_physics_sensors(sub)
            safe_torque, slip_score, active_cells = zc_bridge.step_full_pipeline(
                sim_sensors, base_torque
            )
            if slip_score > max_slip_in_window:
                max_slip_in_window = slip_score
            if safe_torque > max_torque_in_window:
                max_torque_in_window = safe_torque

        reward, crushed, dropped = self._compute_material_reward(
            peak_torque=max_torque_in_window,
            peak_slip=max_slip_in_window,
        )

        # Keep episode running through full 45-step horizon for dense RL credit assignment
        terminated = False
        truncated = self.current_step >= self.max_steps

        obs_18 = self._build_obs(max_slip_in_window, active_cells)
        obs_19 = np.append(obs_18, np.float32(self.material_id))

        info = {
            "safe_torque": safe_torque,
            "max_torque": max_torque_in_window,
            "slip_score": max_slip_in_window,
            "active_cells": active_cells,
            "crushed": crushed,
            "dropped": dropped,
        }
        return obs_19, reward, terminated, truncated, info

    def _base_contact_profile(self) -> np.ndarray:
        """Generates smooth static spatial contact distribution per material."""
        base_load = 10.0 if self.material_id == 0 else 15.0
        idx = np.arange(16, dtype=np.float32)
        return base_load + 0.8 * np.sin(0.4 * idx)

    def _simulate_physics_sensors(self, sub_tick: int) -> np.ndarray:
        """Simulates material-specific contact load, thermal jitter, and torsional slip."""
        sensors = self._base_contact_profile() + self.np_random.uniform(
            -0.05, 0.05, size=(16,)
        ).astype(np.float32)

        # Step 10..20: Realistic unidirectional gravitational slip & shear drift
        if 10 <= self.current_step <= 20:
            slip_rate = 0.035 if self.material_id == 0 else 0.085
            phase = (self.current_step - 10) * self.substeps + sub_tick
            for i in range(16):
                # Smooth unidirectional tangential drift instead of 28Hz rapid reversal
                sensors[i] += 1.5 * np.sin(0.02 * phase + (i % 4) * 1.5 + slip_rate * phase)

        # Step >= 35: Sustained hardware fault on Sensor #6
        if self.current_step >= 35:
            sensors[6] = 2.0e6
            self.fault_injected = True

        return sensors


    def _compute_material_reward(self, peak_torque: float, peak_slip: float) -> tuple[float, bool, bool]:
        """Dense material-specific crush and drop penalty shaping."""
        crushed = False
        dropped = False

        if self.material_id == 0:
            # Fragile Glass: penalize exceeding 2.60 Nm crush limit & high base torque
            crush_pen = 0.0
            if peak_torque > 2.60:
                crushed = True
                crush_pen = 6.0 * (peak_torque - 2.60)
            if peak_slip > 1.50:
                dropped = True
            reward = 1.0 - crush_pen - (0.5 * min(peak_slip, 5.0)) - (0.35 * (peak_torque**2))
        else:
            # Heavy Tool: tolerates 4.50 Nm, heavily penalizes slip during Step 10..20
            if peak_torque > 4.55:
                crushed = True
            drop_pen = 0.0
            if peak_slip > 0.30:
                dropped = True
                drop_pen = 8.0 * min(peak_slip, 5.0)
            reward = 1.0 - drop_pen - (0.01 * (peak_torque**2))

        return float(reward), crushed, dropped


def evaluate_policy(model: PPO, material_id: int, label: str) -> None:
    """Evaluates learned material-adaptive gains and peak physical metrics."""
    eval_env = MaterialAdaptiveTactileEnv(substeps=20, max_steps=45, fixed_material=material_id)
    obs, _ = eval_env.reset(seed=100)

    peak_torques, peak_slips = [], []
    chosen_params = []
    crushed_any = False
    dropped_any = False
    survived_steps = 0

    for _ in range(45):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        survived_steps += 1

        base_t = float(np.interp(action[0], [-1.0, 1.0], [0.5, 3.0]))
        thresh, gain, decay = zc_bridge.get_active_gains()
        chosen_params.append((base_t, thresh, gain, decay))

        # Exclude initial filter alignment (current_step == 1)
        if eval_env.current_step >= 2:
            peak_torques.append(info["max_torque"])
            peak_slips.append(info["slip_score"])
            crushed_any |= info["crushed"]

        if terminated or truncated:
            break

    # Evaluate physical drop: failed to reach minimum friction hold torque during slip
    min_hold = 1.20 if material_id == 0 else 2.80
    dropped_any = (max(peak_torques) < min_hold)

    avg_base, avg_th, avg_gn, avg_dc = np.mean(chosen_params, axis=0)
    print(f"[{label}] (Survived {survived_steps}/45 steps)")
    print(f"  - Learned Avg Gains : BaseTorque={avg_base:.2f} Nm | Thresh={avg_th:.3f} | Gain={avg_gn:.2f} | Decay={avg_dc:.4f}")
    print(f"  - Kernel Telemetry  : PeakTorque={max(peak_torques):.3f} Nm | PeakSlip={max(peak_slips):.4f} | Crushed={crushed_any} | Dropped={dropped_any}")



if __name__ == "__main__":
    print("=" * 88)
    print(" [PPO TRAINING] Material-Adaptive Gain Optimization on Zero-Copy C Spinal Kernel")
    print("=" * 88)

    train_env = MaterialAdaptiveTactileEnv(substeps=20, max_steps=45)

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=5e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=8,
        gamma=0.98,
        policy_kwargs=dict(net_arch=[64, 64]),
        verbose=0,
        seed=42,
        device="cpu",
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=25_600)
    elapsed_s = time.perf_counter() - t0
    print(f"Completed 25,600 RL steps (512,000 C kernel ticks) in {elapsed_s:.2f} s\n")

    print("-" * 88)
    print(" [EVALUATION] Learned Policy Comparison: Fragile Glass vs. Heavy Tool")
    print("-" * 88)
    evaluate_policy(model, material_id=0, label="CASE 1: Fragile Glass (Crush Limit: 2.60 Nm)")
    evaluate_policy(model, material_id=1, label="CASE 2: Heavy Tool    (Crush Limit: 4.55 Nm)")
    print("=" * 88)


# !PYTHONPATH=.:examples python3 train_material_ppo.py
