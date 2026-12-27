"""Checks the shared settings are internally consistent."""
from src import config


def test_model_path_always_ends_in_zip():
    """SB3 does not add .zip to names containing a dot (e.g. beta0.01)."""
    for c in config.CONDITIONS:
        for s in config.SEEDS:
            assert config.model_path("W", c["tag"], s).endswith(".zip")


def test_model_name_matches_saved_files():
    assert config.model_name("noCB_beta2", 0) == "ppo_noCB_beta2_ppo2_1M_seed0"


def test_condition_tags_are_unique():
    tags = [c["tag"] for c in config.CONDITIONS]
    assert len(tags) == len(set(tags))


def test_three_seeds():
    assert list(config.SEEDS) == [0, 1, 2]


def test_test_time_delays_start_at_zero_and_reach_one_period():
    assert config.DELAYS[0] == 0
    assert config.DELAYS == sorted(config.DELAYS)
    assert config.DELAYS[-1] == config.T_NATURAL


def test_training_delays_are_the_four_used_in_the_study():
    """0.1, 0.2, 1.1 and 1.2 T with T = 162 (rounded to whole steps)."""
    assert list(config.LOOP_DS) == [16, 32, 178, 194]


def test_ppo2_settings_match_stable_baselines_v2_defaults():
    p = config.PPO2_LIKE
    assert p["n_steps"] == 128 and p["batch_size"] == 32 and p["n_epochs"] == 4
    assert p["learning_rate"] == 2.5e-4 and p["ent_coef"] == 0.01
    assert p["gamma"] == 0.99 and p["gae_lambda"] == 0.95 and p["clip_range"] == 0.2
