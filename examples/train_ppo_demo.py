# %%writefile train_ppo_demo.py


"""
train_ppo_demo.py
Fast (~10s) Stable-Baselines3 PPO training demo over the dual-rate TactileSpinalEnv.

Usage:
    pip install -q stable-baselines3
    PYTHONPATH=.:examples python3 examples/train_ppo_demo.py
"""

import os
import sys
import time
import numpy as np
from stable_baselines3 import PPO

# Support execution from either repository root or examples/ directory
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from gym_tactile_env import TactileSpinalEnv


def evaluate_policy(env: TactileSpinalEnv, model=None, episodes: int = 5) -> tuple[float, float, float]:
    """Evaluates mean episode return, mean slip score, and mean actuator torque."""
    total_rewards = []
    mean_slips = []
    mean_torques = []

    for ep in range(episodes):
        obs, info = env.reset(seed=100 + ep)
        ep_rew = 0.0
        ep_slips = []
        ep_torques = []
        done = False

        while not done:
            if model is None:
                # Fixed nominal baseline action: [base_torque=1.75Nm, thresh=0.16, gain=2.25, decay=0.975]
                action = np.zeros(4, dtype=np.float32)
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)
            ep_rew += reward
            ep_slips.append(info["slip_score"])
            ep_torques.append(info["safe_torque"])
            done = terminated or truncated

        total_rewards.append(ep_rew)
        mean_slips.append(float(np.mean(ep_slips)))
        mean_torques.append(float(np.mean(ep_torques)))

    return float(np.mean(total_rewards)), float(np.mean(mean_slips)), float(np.mean(mean_torques))


def main() -> None:
    print("=" * 88)
    print(" [RL DEMO] Fast PPO Policy Optimization over 1 kHz Bare-Metal C Spinal Kernel")
    print("=" * 88)

    env = TactileSpinalEnv(substeps=20, max_steps=40)

    # 1. Benchmark fixed-gain baseline before RL training
    base_rew, base_slip, base_trq = evaluate_policy(env, model=None, episodes=5)
    print(f"[BASELINE] Fixed Nominal Gains -> Mean Return: {base_rew:+7.3f} | Avg Slip: {base_slip:.4f} | Avg Torque: {base_trq:.3f} Nm")

    # 2. Configure lightweight MLP PPO agent on CPU (avoids GPU transfer overhead for 18-D obs)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        n_steps=512,
        batch_size=64,
        n_epochs=5,
        gamma=0.98,
        policy_kwargs=dict(net_arch=[64, 64]),
        verbose=0,
        seed=42,
        device="cpu",
    )

    total_rl_steps = 15360  # 30 PPO rollout updates x 512 steps (= 307,200 C kernel ticks)
    t0 = time.perf_counter()
    model.learn(total_timesteps=total_rl_steps)
    elapsed_s = time.perf_counter() - t0

    rl_sps = total_rl_steps / elapsed_s
    c_ticks_per_sec = (total_rl_steps * env.substeps) / elapsed_s

    print("-" * 88)
    print(f"[TRAINING] Completed {total_rl_steps:,} RL steps ({total_rl_steps * env.substeps:,} C kernel ticks) in {elapsed_s:.2f} s")
    print(f" -> Closed-Loop Throughput : {rl_sps:,.0f} RL steps/s | {c_ticks_per_sec:,.0f} C kernel ticks/s")
    print("-" * 88)

    # 3. Evaluate learned adaptive VLA gain policy
    rl_rew, rl_slip, rl_trq = evaluate_policy(env, model=model, episodes=5)
    print(f"[TRAINED ] Adaptive PPO Policy -> Mean Return: {rl_rew:+7.3f} | Avg Slip: {rl_slip:.4f} | Avg Torque: {rl_trq:.3f} Nm")

    # 4. Inspect single-episode trajectory of learned policy across slip & fault events
    obs, info = env.reset(seed=777)
    print("\n[TRAJECTORY] Learned Policy Adaptive Action Trace (Single Episode):")
    for step_idx in range(1, 36):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if step_idx in (5, 11, 20, 26):
            cmd_base = float(np.interp(action[0], [-1.0, 1.0], [0.5, 3.0]))
            cmd_thresh = float(np.interp(action[1], [-1.0, 1.0], [0.05, 0.50]))
            cmd_gain = float(np.interp(action[2], [-1.0, 1.0], [0.5, 4.0]))
            print(
                f"  Step {step_idx:02d} | Alive: {info['active_cells']:2d}/16 "
                f"| VLA(Base={cmd_base:.2f}Nm, Thresh={cmd_thresh:.2f}, Gain={cmd_gain:.2f}) "
                f"| OutTorque={info['safe_torque']:.3f}Nm | Slip={info['slip_score']:.4f}"
            )
    env.close()
    print("=" * 88)


if __name__ == "__main__":
    main()



# !pip install -q stable-baselines3 && PYTHONPATH=. python3 train_ppo_demo.py
