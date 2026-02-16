"""Base class for game-specific wrappers.

Each game gets a wrapper that:
- Parses raw observation strings from the Java bridge into structured state
- Converts between action formats (index <-> string)
- Provides a state hash for RL agents
- Trusts the Java engine for game-over detection
"""

from abc import ABC, abstractmethod


class GameWrapper(ABC):
    """Abstract base for game-specific observation/action handling."""

    def __init__(self):
        self.is_game_over = False

    @abstractmethod
    def reset(self):
        """Clear state for a new episode."""
        self.is_game_over = False

    @abstractmethod
    def parse_turn(self, read_fn, first_obs=None):
        """Read a full turn's observations from the bridge.

        Args:
            read_fn: callable(agent_idx) -> str, reads one line from bridge.
            first_obs: optional pre-read first observation (from env.reset()).

        Returns:
            tuple: (state_hash, valid_moves_as_indices) or None if game over.
        """
        pass

    @abstractmethod
    def action_to_str(self, action_idx: int) -> str:
        """Convert an action index to the string the Java engine expects."""
        pass

    @abstractmethod
    def str_to_action(self, action_str: str) -> int:
        """Convert a Java engine action string to an action index."""
        pass

    @property
    @abstractmethod
    def action_space_n(self) -> int:
        """Total number of possible actions."""
        pass
