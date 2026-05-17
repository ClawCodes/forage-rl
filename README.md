# forage-rl

Foraging reinforcement learning experiments comparing tabular, successor
representation, and neural agents across trajectory generation, model
inference, perturbation recovery, and artifact-regeneration workflows.

## Install

This project uses `uv` and requires Python `>=3.12`.

```bash
uv sync
```

Neural agents use PyTorch as a required dependency. Linux and Windows installs
resolve Torch from the PyTorch CPU wheel index configured in `pyproject.toml`;
neural agents run CPU-only.

For development, install the dev dependency group too:

```bash
uv sync --group dev
```

Useful checks while developing:

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```

The package also exposes a convenience CLI:

```bash
uv run forage --help
```

## Agents

Registered agent tokens are defined in `forage_rl/agents/registry.py`. Use
these names with `--agents`, `--source-agents`, and `--compare-to`.

| Token | Implementation | Kind | Notes |
| --- | --- | --- | --- |
| `mbrl` | `agents/model_based.py` | Tabular | Model-based RL with known transitions and learned rewards. |
| `q_learning` | `agents/q_learning.py` | Tabular | Registered as time-aware Q-learning with Boltzmann action selection. |
| `sr_td` | `agents/sr_td.py` | Tabular SR | Successor representation learned directly from TD updates. |
| `sr_mb` | `agents/sr_mb.py` | Tabular SR | Successor representation recomputed from a learned transition model. |
| `sr_dyna` | `agents/sr_dyna.py` | Tabular SR | State-action SR with replay. |
| `dqn` | `agents/dqn.py` | Neural | Feed-forward DQN with replay and target networks. |
| `elman` | `agents/recurrent.py` | Neural recurrent | Recurrent Q-agent with an Elman/RNN core. |
| `gru` | `agents/recurrent.py` | Neural recurrent | Recurrent Q-agent with a GRU core. |
| `lstm` | `agents/recurrent.py` | Neural recurrent | Recurrent Q-agent with an LSTM core. |

`dqn`, `elman`, `gru`, and `lstm` are PyTorch-backed and run on CPU only.
Neural workloads still use multiprocessing with `spawn`.

Available neural context modes:

- `observation_only`: `observation_one_hot`
- `prev_reward`: `observation_one_hot + prev_reward`
- `prev_reward_time`: `observation_one_hot + normalized_time_spent + prev_reward`
- `prev_action_reward_time`:
  `observation_one_hot + normalized_time_spent + prev_reward + prev_action_one_hot`

Non-default neural artifacts use distinct suffixes so they do not collide:

- `observation_only -> _observation_only`
- `prev_reward -> _prev_reward`
- `prev_reward_time -> _prev_reward_time`

## How It Works

The main data flow is:

1. A `Maze` is built from a TOML maze spec in
   `forage_rl/environments/maze_specs/`.
2. An agent is constructed through `get_agent(Agent.<name>, maze, ...)`.
3. `agent.train()` runs one training run and returns a `RunDataset`.
4. A `RunDataset` contains one `Trajectory` per episode.
5. A `Trajectory` contains ordered `Transition` or `TimedTransition` records.
6. Trajectory generation saves run datasets under `data/trajectories/`.
7. Model inference replays saved datasets through evaluator agents and saves
   log-likelihood arrays under `data/logprobs/`.
8. Pretrained neural evaluators save Torch checkpoints under
   `data/checkpoints/`.
9. Plotting and artifact regeneration write figures under `outputs/figures/`.

`Trajectory` means exactly one episode. `RunDataset` is the persisted unit for a
single agent training run and may contain many episodes.

Inference, checkpoint loading, and plotting are horizon-strict: a requested
custom horizon only uses artifacts generated for that exact horizon, and stale
artifacts without horizon metadata must be regenerated.

## Project Structure

- `forage_rl/agents/`: agent implementations and registry dispatch.
- `forage_rl/agents/base/`: shared base classes:
  `BaseAgent`, `TabularAgentBase`, `BaseSRAgent`, and `NeuralAgentBase`.
- `forage_rl/agents/context.py`: neural input context modes and feature schema.
- `forage_rl/agents/identities.py`: policy/evaluator identity objects used in
  artifact names and plots.
- `forage_rl/environments/`: `Maze`, maze spec validation, and built-in TOML
  maze specs.
- `forage_rl/experiments/`: executable experiment pipelines for generation,
  inference, checkpoint training, perturbation recovery, and full artifact
  regeneration.
- `forage_rl/analysis/`: benchmark and recovery-analysis helpers.
- `forage_rl/visualization/`: plotting helpers.
- `forage_rl/utils/`: artifact naming, IO, Torch, and validation helpers.
- `forage_rl/types.py`: `Transition`, `TimedTransition`, `Trajectory`, and
  `RunDataset`.
- `tests/`: pytest coverage for agents, environments, analysis, CLI, and plots.
- `data/`: generated trajectories, log-likelihoods, and checkpoints.
- `outputs/`: generated figures.

Generated files in `data/` and `outputs/` are experiment artifacts, not source
code. Be deliberate when staging them.

## Adding Agents

Use the existing base classes instead of starting from scratch:

- Use `TabularAgentBase` when the agent owns a `QTable` and exposes a greedy
  tabular policy.
- Use `BaseSRAgent` for successor-representation agents that share SR reward
  and Q-cache behavior.
- Use `NeuralAgentBase` for PyTorch-backed Q agents. Neural agents are CPU-only
  and keep checkpoints as Torch `.pt` files.
- Use `BaseAgent` directly only when the agent does not fit the tabular,
  successor-representation, or neural contracts.

Minimum integration steps:

1. Add the implementation under `forage_rl/agents/`.
2. Implement `train(verbose: bool = True) -> RunDataset`.
3. Implement `simulate(trajectory: Trajectory) -> list[float]`.
4. Register the token in `Agent` and `_AGENT_REGISTRY` in
   `forage_rl/agents/registry.py`.
5. Export the class from `forage_rl/agents/__init__.py` if it should be part of
   the public package API.
6. Add focused tests under `tests/agents/`.
7. Update this README if the new agent should be user-facing.

`simulate()` is used by model inference. It should return one log-likelihood per
observed transition and update the evaluator's internal state as it consumes the
trajectory.

Dwell-time based agents should use the shared helpers in
`forage_rl/agents/base/time.py`. Agents that model time spent as consecutive
same-state decisions should reject explicit transition-duration maze specs.

## Adding Maze Specs

Built-in mazes live under `forage_rl/environments/maze_specs/`. The filename
without extension becomes the maze name accepted by experiment entry points.

Maze specs are TOML files validated by `MazeSpec`. State ids must be
contiguous, transition probabilities for each `(state, action)` pair must sum to
`1.0`, and transition formats with and without duration fields cannot be mixed
in the same file.

To load a custom maze spec in Python:

```python
from forage_rl.environments import Maze
from forage_rl.environments.spec_loader import load_maze_spec

spec = load_maze_spec("/path/to/my_maze.toml")
maze = Maze(spec)
```

## Trajectory Generation

```bash
uv run python -m forage_rl.experiments.generate_trajectories \
  --agents mbrl q_learning sr_td sr_mb sr_dyna dqn elman gru lstm \
  --maze full
```

The canonical artifact pipeline generates `200` episodes per run dataset by
default so learning curves and aggregate trajectory plots reflect later-stage
behavior instead of the first few episodes only.

Run dataset paths:

- `data/trajectories/{maze}_{FO|PO}_{agent}_run_dataset_{run_id}.npz`
- `data/trajectories/{maze}_{FO|PO}_{agent}_run_dataset_{run_id}.json`

Custom-horizon run datasets add `_h{horizon}` immediately after `{FO|PO}` so
they remain distinct from the built-in default-horizon artifacts.

## Pretrained Neural Evaluators

Train canonical default-context final checkpoints for all neural agents with:

```bash
uv run python -m forage_rl.experiments.train_pretrained_agents \
  --agents all \
  --maze simple
```

Canonical checkpoint paths:

- `data/checkpoints/{maze}_{FO|PO}_{agent}_final.pt`
- `data/checkpoints/{maze}_{FO|PO}_{agent}_final.json`

Custom-horizon checkpoints also use an `_h{horizon}` suffix after `{FO|PO}`.

## Inference

Evaluator tokens support fresh and pretrained neural evaluators:

```bash
uv run python -m forage_rl.experiments.model_inference \
  --source-agents mbrl q_learning \
  --compare-to mbrl q_learning dqn:fresh dqn:pretrained elman:fresh elman:pretrained gru:fresh gru:pretrained lstm:fresh lstm:pretrained \
  --maze simple
```

`all` expands to every registered agent in fresh mode only. Fresh neural
evaluators are deterministic by default and seeded with `0` unless overridden
via `--seed`.

Run-level inference preserves evaluator learning state across episodes within a
single `RunDataset`, while recurrent hidden state resets at each episode
boundary.

## Legacy Artifact Pipeline

Run the older artifact pipeline with:

```bash
uv run python -m forage_rl.experiments.regenerate_artifacts --train-pretrained
```

By default it:

- refreshes canonical neural checkpoints in `data/checkpoints/`
- generates run datasets for the default source agents in `data/trajectories/`
- runs inference with tabular fresh evaluators plus all neural agents in both
  fresh and pretrained modes, writing log-likelihood outputs to
  `data/logprobs/`
- renders figures to `outputs/figures/`

The default settings cover `simple/FO`, `full/FO`, and `full/PO`.

Aggregate trajectory figures are source-policy plots from generated run
datasets. `fresh` and `pretrained` evaluator modes apply only to the model
inference comparison outputs.

## Fast Long-Horizon Smoke Graphs

For a quick smoke run that renders `full/FO` and `full/PO` graphs with
600-step trajectories and no pretrained-checkpoint retraining, run:

```bash
uv run python -m forage_rl.experiments.regenerate_artifacts \
  --mazes full \
  --observability all \
  --num-runs 2 \
  --num-episodes 1 \
  --num-datasets 2 \
  --horizon 600 \
  --evaluator-mode fresh
```

Interpretation:

- `--num-episodes 1` means one 600-step episode per run dataset.
- Aggregate trajectory figures are the main full-trajectory graphs for this
  smoke test.
- Episode-return figures will show one point per agent, which is expected here.
- Aggregate trajectory plots remain episode-aligned and should span
  `Transition Within Episode = 1..600`.

Figure x-axis taxonomy:

- episode return plots: `Episode Within Run`
- aggregate trajectory plots: `Transition Within Episode`
- likelihood diagnostics: `Observed Transitions`

Aggregate trajectory plots pool all episodes from one homogeneous matched
cohort of saved runs. When mixed saved cohorts exist, they automatically select
the longest homogeneous matched cohort before plotting.

Use `--horizon` on generation, inference, pretrained-checkpoint training, and
artifact regeneration when you want longer or shorter episodes than the built-in
maze default. `--num-episodes` changes how many episodes are generated per run;
`--horizon` changes how many transitions each episode can contain.
