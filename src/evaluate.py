import numpy as np
from stable_baselines3 import PPO

from src import config
from src.wrappers import ChargeBalancedWrapper, DelayWrapper
from src.osc_env_gymnasium import oscillatorEnv
from src.analysis import slow


def make_env(cb, amp=1.0, beta=2.0, delay=0):
    inner = DelayWrapper(oscillatorEnv(), delay=delay) if delay else oscillatorEnv()
    if cb:
        return ChargeBalancedWrapper(inner, amplitude=amp, beta=beta)
    return inner


def evaluate(path, cb, amp, beta, eval_seed=0, delay=0, slow_part=False, with_reward=False):

    model = PPO.load(path)
    env = make_env(cb, amp=amp, beta=beta, delay=delay)
    obs, info = env.reset(seed=eval_seed)
    zero = np.array([0.0], dtype=np.float32)

    for _ in range(2000):                                   
        obs, _, _, _, info = env.step(zero)
    before, rewards_null = [], []
    for _ in range(2000):                                  
        obs, reward, _, _, info = env.step(zero)
        before.append(info["x"])
        rewards_null.append(reward)
    after, energy, rewards = [], [], []
    for _ in range(5000):                                  
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, _, _, info = env.step(action)
        after.append(info["x"])
        rewards.append(reward)
        energy.append(abs(info["applied"]) if cb else abs(float(action[0])))

    S = np.std(before) / np.std(after[500:])
    out = [float(S), float(np.mean(energy[500:]))]

    if slow_part:
        out.append(float(np.std(slow(after[500:])) / np.std(slow(before))))

    if with_reward:
        out += [float(np.mean(rewards[500:])), float(np.mean(rewards_null))]

    return tuple(out)

def trace(path, cb, amp, beta, n=2000, delay=0):
    model = PPO.load(path)
    env = make_env(cb, amp=amp, beta=beta, delay=delay)
    obs, info = env.reset(seed=0); zero = np.array([0.0], dtype=np.float32)
    for _ in range(4000): obs, _, _, _, info = env.step(zero)
    xs, us = [], []
    for _ in range(n):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        xs.append(info["x"]); us.append(info["applied"] if cb else float(action[0]))
    return np.array(xs), np.array(us)

## Const DC input run
def evaluate_const(c, cb, amp, beta, eval_seed=0, delay=0):
    env = ChargeBalancedWrapper(DelayWrapper(oscillatorEnv(), delay=delay), amplitude=amp, beta=beta) if cb else DelayWrapper(oscillatorEnv(), delay=delay)
    obs, info = env.reset(seed=eval_seed)
    zero = np.array([0.0], dtype=np.float32)

    for _ in range(2000):
        obs, _, _, _, info = env.step(zero)
    before = []
    for _ in range(2000):
        obs, _, _, _, info = env.step(zero); before.append(info["x"])
    after, energy = [], []
    for _ in range(5000):
        action = np.array([c], dtype="float32")
        obs, _, _, _, info = env.step(action)
        after.append(info["x"])
        energy.append(abs(info["applied"]) if cb else abs(float(action[0])))

    S = np.std(before) / np.std(after[500:])
    return S, float(np.mean(energy[500:]))