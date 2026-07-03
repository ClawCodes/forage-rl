import tomllib

import pytest

from forage_rl.config import MAZE_SPECS_DIR
from forage_rl.environments.specs import MazeSpec


class TestSpecs:
    def test_expand_compact_format_returns_flattened_simple_maze(self):
        # Arrange
        with open(MAZE_SPECS_DIR / "simple.toml", "rb") as f:
            raw_data = tomllib.load(f)

        # Verify input is compact format (states is a dict, not a list)
        assert isinstance(raw_data["states"], dict)

        # Act
        result = MazeSpec._expand_compact_format(raw_data)  # type: ignore

        # Assert
        # States expanded from dict to list of dicts
        assert len(result["states"]) == 2
        assert result["states"][0] == {
            "id": 0,
            "label": "Upper Patch",
            "decay": 0.2,
            "observation_group": 0,
        }
        assert result["states"][1] == {
            "id": 1,
            "label": "Lower Patch",
            "decay": 3.0,
            "observation_group": 1,
        }

        # Transitions expanded from action-name keyed dicts to flat list of dicts
        assert len(result["transitions"]) == 4
        # State 0 stay -> action index 0
        assert result["transitions"][0] == {
            "state": 0,
            "action": 0,
            "next_state": 0,
            "prob": 1.0,
        }
        # State 0 leave -> action index 1
        assert result["transitions"][1] == {
            "state": 0,
            "action": 1,
            "next_state": 1,
            "prob": 1.0,
        }
        # State 1 stay -> action index 0
        assert result["transitions"][2] == {
            "state": 1,
            "action": 0,
            "next_state": 1,
            "prob": 1.0,
        }
        # State 1 leave -> action index 1
        assert result["transitions"][3] == {
            "state": 1,
            "action": 1,
            "next_state": 0,
            "prob": 1.0,
        }

    def test_expand_compact_format_preserves_observation_labels(self):
        with open(MAZE_SPECS_DIR / "simple.toml", "rb") as f:
            raw_data = tomllib.load(f)

        result = MazeSpec._expand_compact_format(raw_data)  # type: ignore

        assert result["maze"]["observation_labels"] == ["Upper Patch", "Lower Patch"]

    def test_compact_transition_rows_must_be_state_probability_pairs(self):
        raw_data = {
            "maze": {
                "name": "invalid-transition-test",
                "horizon": 5,
                "initial_state": 0,
                "action_labels": ["stay"],
            },
            "states": {
                "0": {
                    "label": "Patch",
                    "decay": 0.1,
                    "observation_group": 0,
                    "transitions": {"stay": [[0, 1.0, 2]]},
                }
            },
        }

        with pytest.raises(ValueError, match="Transition outcome must be"):
            MazeSpec.model_validate(raw_data)
