import sys

from forage_rl.agents.context import (
    DEFAULT_NEURAL_CONTEXT_MODE,
    NeuralContextMode,
    validate_context_mode,
)
from forage_rl.agents.registry import (
    Agent,
    neural_agents,
    recurrent_agents,
    registered_agents,
)
from forage_rl.agents.identities import EvaluatorMode, EvaluatorIdentity, PolicyIdentity
from forage_rl import cli
from forage_rl.experiments.model_inference import _parse_evaluators


def test_pipeline_inference_includes_source_fresh_evaluator(monkeypatch):
    captured: dict[str, object] = {}

    def fake_generation_experiment(**kwargs):
        captured["generation"] = kwargs

    def fake_inference_experiment(**kwargs):
        captured["inference"] = kwargs

    def fake_plot_trajectory_stats(*args, **kwargs):
        captured.setdefault("trajectory_plots", []).append((args, kwargs))

    def fake_plot_comparison(*args, **kwargs):
        captured["comparison_plot"] = (args, kwargs)

    monkeypatch.setattr(cli, "run_generation_experiment", fake_generation_experiment)
    monkeypatch.setattr(cli, "run_inference_experiment", fake_inference_experiment)
    monkeypatch.setattr(cli, "plot_aggregate_trajectory_stats", fake_plot_trajectory_stats)
    monkeypatch.setattr(cli, "plot_aggregate_comparison", fake_plot_comparison)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "forage",
            "--source",
            "q_learning",
            "--compare-to",
            "mbrl",
            "--num-runs",
            "1",
            "--num-episodes",
            "1",
            "--num-datasets",
            "1",
            "--yes",
            "--quiet",
        ],
    )

    cli.main()

    inference_kwargs = captured["inference"]
    assert isinstance(inference_kwargs, dict)
    assert inference_kwargs["compare_to"] == [
        Agent.MBRL,
        EvaluatorIdentity(agent=Agent.Q_LEARNING, mode=EvaluatorMode.FRESH),
    ]

    comparison_args, _ = captured["comparison_plot"]
    assert comparison_args[1] == [Agent.MBRL]


def test_non_neural_identities_do_not_carry_context_mode():
    assert PolicyIdentity(agent=Agent.MBRL).context_mode is None
    assert (
        EvaluatorIdentity(
            agent=Agent.MBRL,
            context_mode=NeuralContextMode.PREV_REWARD,
        ).context_mode
        is None
    )
    assert EvaluatorIdentity(agent=Agent.DQN).context_mode == DEFAULT_NEURAL_CONTEXT_MODE


def test_registry_agent_groups_are_derived_from_specs():
    assert registered_agents() == list(Agent)
    assert neural_agents() == [Agent.DQN, Agent.ELMAN, Agent.GRU, Agent.LSTM]
    assert recurrent_agents() == [Agent.ELMAN, Agent.GRU, Agent.LSTM]


def test_drqn_alias_is_not_supported():
    try:
        Agent("drqn")
    except ValueError:
        return
    raise AssertionError("drqn should not be accepted; use lstm")


def test_evaluator_mode_is_validated():
    try:
        EvaluatorIdentity(agent=Agent.DQN, mode="unknown")  # type: ignore[arg-type]
    except ValueError:
        return
    raise AssertionError("unknown evaluator mode should not be accepted")


def test_legacy_context_is_not_supported():
    try:
        validate_context_mode("legacy_context")
    except ValueError:
        return
    raise AssertionError("legacy_context should not be accepted")


def test_bare_neural_evaluator_uses_requested_context_mode():
    assert _parse_evaluators(["dqn"], NeuralContextMode.PREV_REWARD) == [
        EvaluatorIdentity(
            agent=Agent.DQN,
            mode=EvaluatorMode.FRESH,
            context_mode=NeuralContextMode.PREV_REWARD,
        )
    ]


def test_source_fresh_evaluator_uses_neural_context_mode():
    compare_to = cli._with_source_fresh_evaluator(
        [Agent.MBRL],
        Agent.DQN,
        NeuralContextMode.PREV_REWARD,
    )

    assert compare_to[-1] == EvaluatorIdentity(
        agent=Agent.DQN,
        mode=EvaluatorMode.FRESH,
        context_mode=NeuralContextMode.PREV_REWARD,
    )
