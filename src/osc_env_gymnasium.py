# Adapted from cviaai/RL-DBS (gym_oscillator/envs/osc_env.py), commit 2395a62.
# Copyright (c) 2020 cviaai. MIT License, see THIRD_PARTY.md.
# Changes: ported to the Gymnasium 1.x API.

import gymnasium as gym
import numpy as np
import oscillator_cpp
from gymnasium.spaces import Box

import gymnasium as gym
import numpy as np
import oscillator_cpp
from gymnasium.spaces import Box


class oscillatorEnv(gym.Env):
  metadata = {'render.modes': ['human']}
  def __init__(self, len_state=250, ep_length=10000, nosc=1000, epsilon=0.03, frrms=0.1, random=False,
               sigmoid=False):
    super(oscillatorEnv, self).__init__()
    if random:
        epsilon = np.random.uniform(0.03, 0.5)
    self.y = oscillator_cpp.init(nosc, epsilon, frrms)
    self.nosc = nosc
    self.epsilon = epsilon
    self.frrms = frrms
    self.ep_length = ep_length
    self.dim = 1
    self.action_space = Box(low=-1, high=1, shape=(1,), dtype=np.float32)
    self.observation_space = Box(low=-1.5, high=1.5, shape=(len_state,), dtype=np.float32)
    self.x_val = oscillator_cpp.Calc_mfx(self.y)
    self.y_val = oscillator_cpp.Calc_mfy(self.y)
    self.done = False
    self.current_step = 0
    self.y_state = []
    self.x_state = []
    self.len_state = len_state
    self.reset()

  def step(self, action):
      """Returns: obs (len_state,), reward, terminated (always False),
      truncated (episode reached ep_length), info {"x": mean field X}"""
      val = float(action[0])
      self.y = oscillator_cpp.Pertrubation(self.y, val)
      self.y = oscillator_cpp.Make_step(self.y)
      self.x_val = oscillator_cpp.Calc_mfx(self.y)
      self.y_val = oscillator_cpp.Calc_mfy(self.y)
      self.y_state.append(self.y_val)
      self.x_state.append(self.x_val)
      if len(self.y_state) > self.len_state:
          self.y_state = self.y_state[1:]
          self.x_state = self.x_state[1:]
      self.current_step += 1
      self.done = self.current_step >= self.ep_length
      arrayed_version = np.array(self.y_state, dtype="float32")
      return arrayed_version, float(self.Reward(self.x_val, self.x_state, val)), False, self.done, {"x": self.x_val}

  def reset(self, seed=None, options=None):
    """Returns: (observation, info)"""
    super().reset(seed=seed)
    self.current_step = 0
    self.y_state = []
    self.x_state = []
    self.y = oscillator_cpp.init(self.nosc, self.epsilon, self.frrms)
    for i in range(self.len_state):
        self.y = oscillator_cpp.Make_step(self.y)
        self.x_val = oscillator_cpp.Calc_mfx(self.y)
        self.y_val = oscillator_cpp.Calc_mfy(self.y)
        self.y_state.append(self.y_val)
        self.x_state.append(self.x_val)
        if len(self.y_state) > self.len_state:
            self.y_state = self.y_state[1:]
            self.x_state = self.x_state[1:]
    arrayed_version = np.array(self.y_state, dtype="float32")
    return arrayed_version, {}

  def render(self, mode='human', close=False):
    pass

  def Reward(self, x, x_state, action_value, baseline=False):
    return -(x - np.mean(x_state))**2 - 2*np.abs(action_value)