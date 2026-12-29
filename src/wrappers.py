import collections
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box

class ChargeBalancedWrapper(gym.Wrapper):
    def __init__(self, env, amplitude=1.0, beta=2):
        super().__init__(env)
        self.beta = beta
        self.amplitude = amplitude
        self.observation_space = Box(low=np.append(np.full(250, -1.5), -1).astype("float32"), high=np.append(np.full(250, 1.5), 1).astype("float32"), shape=(251,), dtype="float32")

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.prev_action = np.zeros(1, dtype="float32")
        return np.append(obs, self.prev_action).astype("float32"), info

    def step(self, action):
        # Not clipped and just halved to keep all info but also same limits as agents action space
        applied = self.amplitude * (action - self.prev_action)/2
        obs, reward, terminated, truncated, info = self.env.step(applied)

        # Need to change reward with new beta
        a = abs(float(info.get("delivered", applied[0])))
        reward += 2*a - self.beta*a

        self.prev_action = np.array(action, dtype="float32").copy()
        info["applied"] = float(applied[0])
        return np.append(obs, self.prev_action).astype("float32"), reward, terminated, truncated, info

class DelayWrapper(gym.Wrapper):
    def __init__(self, env, delay=0):
      super().__init__(env)
      self.delay = delay

    def reset(self, seed=None, options=None):
      self.action_buffer = collections.deque([np.zeros(1, dtype=np.float32)] * self.delay, maxlen=self.delay)
      obs, info = self.env.reset(seed=seed, options=options)
      return obs, info

    def step(self, action):

      if self.delay == 0:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["delivered"] = float(action[0])
        return obs, reward, terminated, truncated, info

      action = np.array(action, dtype=np.float32).copy()

      current_act = self.action_buffer.popleft()
      self.action_buffer.append(action)
      obs, reward, terminated, truncated, info = self.env.step(current_act)
      info["delivered"] = float(current_act[0])

      return obs, reward, terminated, truncated, info