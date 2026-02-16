"""Ultimate Tic-Tac-Toe game wrapper.

Transforms raw bridge observations into structured game state for RL agents.
Trusts the Java engine's GAMEOVER signal for episode termination.
"""

import numpy as np
from .base import GameWrapper


class UTTTWrapper(GameWrapper):
    """Wrapper for Ultimate Tic-Tac-Toe.

    Tracks a 9x9 board and macro-board constraint.
    Parses the UTTT protocol: opponent_move, valid_count, valid_moves[].
    Action space: 81 (9 rows * 9 cols), action index = row * 9 + col.
    """

    ACTION_SPACE_N = 81

    def __init__(self):
        super().__init__()
        self.board = np.zeros((9, 9), dtype=np.int8)
        self.next_macro = (-1, -1)

    def reset(self):
        super().reset()
        self.board[:] = 0
        self.next_macro = (-1, -1)

    def update_board(self, move_str: str, player_id: int):
        """Apply a move to the board.

        Args:
            move_str: "row col" string from the engine.
            player_id: 0-based player index (0 or 1).
        """
        # print(f"DEBUG: update_board move='{move_str}' pid={player_id}")
        try:
            r, c = map(int, move_str.split())
            if r == -1:
                return  # null/first move
            self.board[r, c] = player_id + 1

            # Update macro constraint
            macro_r = r % 3
            macro_c = c % 3

            is_full = True
            for i in range(3):
                for j in range(3):
                    if self.board[macro_r * 3 + i, macro_c * 3 + j] == 0:
                        is_full = False
                        break
                if not is_full:
                    break

            self.next_macro = (-1, -1) if is_full else (macro_r, macro_c)
        except ValueError:
            pass

    def parse_turn(self, read_fn, first_obs=None):
        """Parse one full turn from the bridge.

        Protocol per turn:
            1. opponent_move  ("row col" or "-1 -1")
            2. valid_count    (int)
            3. valid_moves[]  (valid_count lines of "row col")

        Args:
            read_fn: callable() -> str, reads one observation line.
            first_obs: if set, used as the opponent_move line instead of read_fn.

        Returns:
            dict with keys:
                - "opp_move": str, the opponent's move
                - "state_hash": int, hash of current board state
                - "valid_moves": list[int], valid action indices
            Or None if game is over.
        """
        # 1. Opponent move
        opp_move = first_obs if first_obs is not None else read_fn()
        # print(f"DEBUG: parse_turn opp_move='{opp_move}'")
        if opp_move == "GAMEOVER":
            self.is_game_over = True
            return None
        
        # Apply opponent move to update internal state
        # Parsing turn for current player means the *opponent* just moved.
        # Opponent ID is relative. In AEC env, we need to know who the opponent is?
        # Actually parse_turn is called by the env wrapper.
        # But wait, UTTTWrapper doesn't know whose turn it is?
        # IT DOES NOT! update_board needs player_id. 
        # The env calls update_board? No, check how UTTTWrapper is used.
        
        # 2. Valid moves count
        count_str = read_fn()
        if count_str == "GAMEOVER":
            self.is_game_over = True
            return None

        valid_count = int(count_str)

        # 3. Valid moves
        valid_moves = []
        for _ in range(valid_count):
            m = read_fn()
            if m == "GAMEOVER":
                self.is_game_over = True
                return None
            valid_moves.append(self.str_to_action(m))

        return {
            "opp_move": opp_move,
            "state_hash": self.get_hash(),
            "valid_moves": valid_moves,
        }

    def action_to_str(self, action_idx: int) -> str:
        return f"{action_idx // 9} {action_idx % 9}"

    def str_to_action(self, action_str: str) -> int:
        r, c = map(int, action_str.split())
        return r * 9 + c

    @property
    def action_space_n(self) -> int:
        return self.ACTION_SPACE_N

    def get_hash(self) -> int:
        """Hash the current board + macro constraint for Q-table lookup."""
        h = hash((self.board.tobytes(), self.next_macro))
        # print(f"DEBUG: get_hash={h} next_macro={self.next_macro}")
        return h

    def get_compact_hash(self) -> int:
        """Compact hash: macro-board outcomes + constraint + active sub-board state.

        Includes:
        1. Macro-board state (who won which sub-board).
        2. Next move constraint (which sub-board is active).
        3. EXACT state of the active sub-board (if constrained).

        This allows learning tactics within the active sub-board while keeping
        the state space much smaller than the full game state.
        """
        macro = []
        for mr in range(3):
            for mc in range(3):
                sub = self.board[mr*3:(mr+1)*3, mc*3:(mc+1)*3]
                winner = self._check_sub_winner(sub)
                macro.append(winner)
                
        # Add active sub-board state to hash if constrained
        active_state = None
        if self.next_macro != (-1, -1):
            mr, mc = self.next_macro
            # Extract the 3x3 sub-board
            sub = self.board[mr*3:(mr+1)*3, mc*3:(mc+1)*3]
            active_state = sub.tobytes()
            
        return hash((tuple(macro), self.next_macro, active_state))

    def get_canonical_board(self, player_idx: int) -> np.ndarray:
        """Get board state relative to player_idx.
        
        Args:
            player_idx: 0 or 1.
            
        Returns:
            np.ndarray: 9x9 array where:
                1 = self
                -1 = opponent
                0 = empty
        """
        # Board stores 1 (P0) and 2 (P1).
        # if player_idx == 0:
        #   1 -> 1, 2 -> -1
        # if player_idx == 1:
        #   2 -> 1, 1 -> -1
        
        obs = np.zeros_like(self.board, dtype=np.float32)
        
        target = player_idx + 1 # 1 or 2
        opponent = 2 if target == 1 else 1
        
        obs[self.board == target] = 1.0
        obs[self.board == opponent] = -1.0
        
        return obs
        
    @staticmethod
    def _check_sub_winner(sub):
        """Check if a 3x3 sub-board is won. Returns 0 (open), 1, or 2."""
        for p in (1, 2):
            # Rows and columns
            for i in range(3):
                if all(sub[i, :] == p) or all(sub[:, i] == p):
                    return p
            # Diagonals
            if sub[0,0] == p and sub[1,1] == p and sub[2,2] == p:
                return p
            if sub[0,2] == p and sub[1,1] == p and sub[2,0] == p:
                return p
        return 0
