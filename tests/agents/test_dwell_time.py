from forage_rl.agents.base.dwell_time import next_time_spent


def test_next_time_spent_clamps_same_state_count_to_horizon():
    assert next_time_spent(0, 0, 4, horizon=5) == 4


def test_next_time_spent_resets_after_state_change():
    assert next_time_spent(0, 1, 4, horizon=5) == 0
