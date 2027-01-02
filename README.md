# Effects of Loop Delay on PPO Control of Neural Synchrony for Deep Brain Stimulation

## Coursework task

This project tries to answer whether or not delay affects a PPO RL model used for deep brain stimulation and to what extent. It also investigates whether training with delay can restore suppression.

## Source paper and repository

The source paper is: “Reinforcement learning framework for deep brain
stimulation study,” by Krylov et al. [1]. 

The repository link is: https://github.com/cviaai/RL-DBS 
The commit branch is: 2395a6227687a42142c970b8674f35ae8faed5d1 , and was pushed on Thursday February 17 09:29:43 2022

## My contribution

The code has been ported to Gymnasium, as it was written using gym. Additionally, a charge-balanced wrapper was included which was inspired by another paper written by Krylov et al. [2]. A delay wrapper was also written to both train and test agents with delay d. I also included constant input and no-arrival tests to show residual synchrony is not enough to see how well an agent suppresses synchrony.

## Installation

Make sure the repository is run on Google Colab, as the simulator needs Linux. 
In the Colab cell run 

`!git clone https://github.com/xibuifgo/RL-coursework /content/repo`
`%cd /content/repo`
`!bash scripts/setup_colab.sh`

Exact package versions are in requirements.txt, full Colab packages + versions are in environment_full_freeze.txt.

## Data and environment setup

All runs are stored in https://drive.google.com/drive/folders/12vcYcisiRf16010Uj4QEf3v_NCwQcPO_?usp=drive_link

Everything else is in the repository and supplementary folder.

## Running the experiments

**1. Train**  These scripts will generate the trained models. 

| Experiment                                    | Command                                                                                         |
|-----------------------------------------------|-------------------------------------------------------------------------------------------------|
| Baseline and CB agents, no delay (15 models)  | `!python scripts/run_grid.py`                                                                   |
| SB3 default run (1 model)                     | `!python scripts/sb3_defaults.py`                                                               |
| Unconstrained, trained with delay (12 models) | `!python scripts/run_delay_training.py --condition noCB_beta2`                                  |
| CB, trained with delay (6 models)             | `!python scripts/run_delay_training.py --condition --condition CB_amp3_beta0.01 --delays 16 32` |
| No arrival control (3 models)                 | `!python scripts/run_delay_training.py --condition noCB_beta2 --delays 20000`                   |

You can skip this by downloading the runs from the google drive link (see Data & Env. setup) and putting it in your own /content/repo/runs folder. 

**2. Evaluate** These scripts will evaluate your trained models. 

| Command                               | Used for                                |
|---------------------------------------|-----------------------------------------|
| `!python scripts/eval_grid.py`        | Fig. 1                                  |
| `!python scripts/eval_delay.py`       | Fig. 2 and Fig. 3                       |
| `!python scripts/eval_strats.py`      | Table IV, Fig. 5                        |
| `!python scripts/save_traces.py`      | Fig. 4                                  |
| `!python scripts/eval_const.py`       | Fig. 5                                  |
| `!python scripts/eval_checkpoints.py` | Fig. 6                                  |
| `!python scripts/eval_noise.py`       | rewards and action noise                |
| `!python scripts/eval_cb_actions.py`  | outputs of the CB agents                |
| `!python scripts/eval_arrival.py`     | no-arrival                              |
| `!python scripts/measure_period.py`   | measure natural period of oscillation T |
| `!python scripts/check_amp.py`        | choosing amplitude 3 in the paper       |

**Hyperparameters and seeds** each agent uses three seeds (0, 1 and 2) with the default PPO settings found in `src/config.py`. Note that the SB3 defaults agent uses seed 0 only. 
The `configs/` folder records the settings of each trained model.

## Expected runtime

The code was run on the free tier of Google Colab. The software offered one CPU core with two threads. For a training run of 1 million steps, run time ranged from 17 to 36 minutes. The total runtime to train all models was around 15 hours, excluding discarded and unused runs. 

## Regenerating figures and tables

To regenerate figures, run the training and evaluate scripts. Then run the command:
`!python scripts/make_figures.py` 

A png and pdf version of each figure should be generated in the figures folder of your repository.

## Known limitations

- The study only tested three seeds so can not generalise how often each outcome occurs
- Whether an agent suppressed or amplified depended on when training stopped
- Charge-Balanced agents were only tested on 2 delays and one condition, there is no way to know if it would have performed better in different conditions
- Training delays were chosen at delays where the agent lost suppression, results may not apply to agents with different conditions
- Delay was fixed, which does not reflect real devices
- All tests run on simulation, there is no clinical evidence

## Generative AI acknowledgement and collaboration

Claude Opus 5.5 was used. From the coding side it was used to debug code, explain PPO and fix the make figures code. From the report side it helped generate bibtex references when a source did not provide one, helped with Latex formatting and helped check grammar, spelling and technical explanations. AI assistance was also used to make THIRD_PARTY.md and the code in the tests folder so I could check everything was working properly between Colab sessions.

## Citation and licence

[1] D. Krylov, R. Tachet des Combes, R. Laroche, M. Rosenblum, and
D. V. Dylov, “Reinforcement learning framework for deep brain
stimulation study,” in Proceedings of the Twenty-Ninth International
Joint Conference on Artificial Intelligence, ser. IJCAI-PRICAI-2020.
International Joint Conferences on Artificial Intelligence Organization,
2020, p. 2847–2854. [Online]. Available: http://dx.doi.org/10.24963/
ijcai.2020/394
[2] D. Krylov, D. V. Dylov, and M. Rosenblum, “Reinforcement learning
for suppression of collective activity in oscillatory ensembles,” Chaos:
An Interdisciplinary Journal of Nonlinear Science, vol. 30, no. 3, Mar.
2020. [Online]. Available: http://dx.doi.org/10.1063/1.5128909

MIT (see LICENSE). Reused code and its licence are in THIRD_PARTY.md
