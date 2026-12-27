"""Shared settings, imported by every script and by src/ modules. Defined once, here."""
import os
import sys

# Where the rebuilt RL-DBS simulator (oscillator_cpp) lives. Set RLDBS_DIR to override.
RLDBS_DIR = os.environ.get("RLDBS_DIR", "/content/RL-DBS")
if RLDBS_DIR not in sys.path:
    sys.path.insert(0, RLDBS_DIR)

# Where models, results and figures go. Set WORK to override (e.g. a Google Drive folder).
WORK = os.environ.get("WORK", ".")

# Stable Baselines v2 PPO2 defaults (the library the original paper used), in SB3 names
PPO2_LIKE = dict(n_steps=128, batch_size=32, n_epochs=4, learning_rate=2.5e-4,
                 ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                 gae_lambda=0.95, clip_range=0.2, gamma=0.99)
NET_ARCH = [64, 64]
TOTAL_TIMESTEPS = 1_000_000
CKPT_EVERY = 200_000

CONDITIONS = [
    dict(tag="noCB_beta2",       cb=False, amp=1.0, beta=2.0),
    dict(tag="CB_amp1_beta2",    cb=True,  amp=1.0, beta=2.0),
    dict(tag="CB_amp1_beta0.01", cb=True,  amp=1.0, beta=0.01),
    dict(tag="CB_amp3_beta2",    cb=True,  amp=3.0, beta=2.0),
    dict(tag="CB_amp3_beta0.01", cb=True,  amp=3.0, beta=0.01),
]
SEEDS = [0, 1, 2]

T_NATURAL = 162                                   # unstimulated period, in steps
DELAYS = [0, 8, 16, 24, 32, 41, 81, 122, 162]     # tau/T = 0 ... 1.0
LOOP_DS = [16, 32, 178, 194]

DELAY_CONDITIONS = [
    dict(tag="noCB_beta2", cb=False, amp=1.0, beta=2.0),
    # dict(tag="CB_amp3_beta0.01", cb=True, amp=3.0, beta=0.01),
]


def model_name(tag, seed):
    return f"ppo_{tag}_ppo2_1M_seed{seed}"


def model_path(path, tag, seed):
    # explicit .zip: SB3 won't add it to names containing a dot (e.g. beta0.01)
    return f"{path}/runs/{model_name(tag, seed)}.zip"