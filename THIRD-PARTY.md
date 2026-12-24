# Third-party code and attribution

This project builds on **RL-DBS** by cviaai.

- Repository: https://github.com/cviaai/RL-DBS
- Commit used: `2395a6227687a42142c970b8674f35ae8faed5d1`
- Paper: D. Krylov, R. Tachet des Combes, R. Laroche, M. Rosenblum and D. V. Dylov,
  "Reinforcement Learning Framework for Deep Brain Stimulation Study", IJCAI 2020.
  https://doi.org/10.24963/ijcai.2020/394
- Licence: MIT (full text below), from the repository's `LICENSE` file.
  The README's licence badge links to Apache-2.0, but that badge belongs to another project;
  the `LICENSE` file is MIT.

## What is reused

| Item | Use in this project |
|---|---|
| `gym_oscillator/envs/osc_env.py` | Adapted into `src/osc_env_gymnasium.py`: ported to the Gymnasium 1.x API. Physics, observation and reward unchanged. The original copyright notice is kept in the file header. |
| `source_for_build_files/` (C++ neuron simulator and SWIG interface) | Not redistributed here. The setup step clones the RL-DBS repository at the commit above and rebuilds the extension with SWIG 4.2.0 and g++ for the local Python version. |

All other code in this repository (the wrappers, scripts and analysis) is original work,
released under this repository's own MIT licence (see `LICENSE`).

## RL-DBS licence

```
MIT License

Copyright (c) 2020 cviaai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
