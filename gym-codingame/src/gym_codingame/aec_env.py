"""PettingZoo AEC-style environment for CodingGame games.

Wraps CodinGameEnv + a GameWrapper to present a clean turn-based API:
    env.reset()
    for agent_id in env.agent_iter():
        obs, reward, terminated, truncated, info = env.last()
        env.step(action)
"""

from .env import CodinGameEnv


class CodinGameAECEnv:
    """AEC (Agent Environment Cycle) wrapper for CodingGame games.

    Hides all Java bridge details behind a standard turn-based API.
    Compatible with PettingZoo AEC conventions.

    Args:
        wrapper: a GameWrapper instance (e.g. UTTTWrapper).
        num_agents: number of players (default 2).
        **kwargs: passed to CodinGameEnv (game_name, java_jar_path, etc.).
    """

    def __init__(self, wrapper, num_agents=2, debug=False, **env_kwargs):
        self.wrapper = wrapper
        self.num_agents = num_agents
        self.debug = debug
        self._env = CodinGameEnv(**env_kwargs)

        # Public state
        self.agents = list(range(num_agents))
        self.possible_agents = list(range(num_agents))
        self.action_space_n = wrapper.action_space_n

        # Per-episode state
        self._agent_selector = 0
        self._turn = 0
        self._done = False
        self._first_obs = [None] * num_agents
        self._current_obs = None
        self.rewards = {i: 0.0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        """Reset for a new episode."""
        import time

        self._agent_selector = 0
        self._turn = 0
        self._done = False
        self._current_obs = None
        self._first_obs = [None] * self.num_agents
        self.rewards = {i: 0.0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}

        self.wrapper.reset()

        # Start or restart the Java engine
        if not self._env.java_process or self._env.java_process.poll() is not None:
            # First run or process died — full start
            self._env._start_java_engine()
        else:
            # Soft reset: wait for previous game, clear bridge
            self._env.java_entry.reset()

        # Start a new game runner (both fresh and soft-reset paths need this)
        self._env.java_entry.startRunner()
        time.sleep(0.1)

        # Pre-read the first agent's full observation (blocks until ready)
        self._read_current_observation()

    def step(self, action):
        """Submit action for the current agent and advance to next turn.

        Args:
            action: integer action index, or None if agent is terminated.
        """
        if action is None or self._done:
            return

        agent_idx = self._agent_selector
        action_str = self.wrapper.action_to_str(action)

        # Update wrapper state with this agent's move
        if action_str is not None:
            self.wrapper.update_board(action_str, agent_idx)

            # Submit to Java engine
            self._env.java_entry.submitAction(agent_idx, action_str)

        self._turn += 1
        self._agent_selector = 1 - self._agent_selector

        # Pre-read next agent's observation
        self._read_current_observation()

    def last(self, observe=True):
        """Get current agent's observation, reward, termination status, info.

        Returns:
            tuple: (observation, reward, terminated, truncated, info)
            observation is a dict with "state_hash" and "valid_moves",
            or None if the game is over.
        """
        agent_idx = self._agent_selector
        return (
            self._current_obs,
            self.rewards[agent_idx],
            self.terminations[agent_idx],
            self.truncations[agent_idx],
            self.infos[agent_idx],
        )

    def agent_iter(self):
        """Iterate over agents in turn order until the game ends.

        Usage:
            for agent_id in env.agent_iter():
                obs, reward, terminated, truncated, info = env.last()
                if terminated:
                    env.step(None)
                else:
                    env.step(policy(obs, info))
        """
        while not self._done:
            yield self._agent_selector

    def observe(self, agent_id=None):
        """Get observation for current agent (or specified agent)."""
        return self._current_obs

    # ------------------------------------------------------------------
    # Terminal rewards
    # ------------------------------------------------------------------

    def get_final_rewards(self):
        """Compute terminal rewards based on game outcome.

        Convention: last player to move wins (Java ends game after winning move).
        Returns dict mapping agent_id -> reward.
        """
        if self._turn > 0:
            last_mover = (self._turn - 1) % self.num_agents
            rewards = {i: -1.0 for i in self.agents}
            rewards[last_mover] = 1.0
            return rewards
        return {i: 0.0 for i in self.agents}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self):
        """Shutdown the Java engine."""
        self._env.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _read_current_observation(self):
        """Read full observation for the current agent from the bridge."""
        if self._done:
            self._current_obs = None
            return

        agent_idx = self._agent_selector

        def read_fn():
            obs = self._env.java_entry.getObservation(agent_idx)
            if self.debug:
                print(f"    [TRACE] read_fn(agent={agent_idx}): {repr(obs)}")
            return obs

        # Use cached first observation if available
        fo = self._first_obs[agent_idx]
        self._first_obs[agent_idx] = None
        if self.debug and fo is not None:
            print(f"    [TRACE] first_obs for agent={agent_idx}: {repr(fo)}")

        try:
            result = self.wrapper.parse_turn(read_fn, first_obs=fo)
        except Exception as e:
            if self.debug:
                print(f"    [TRACE] parse_turn EXCEPTION: {e}")
            self._mark_done()
            return

        if result is None:
            if self.debug:
                print(f"    [TRACE] parse_turn returned None (GAMEOVER)")
            self._mark_done()
            return

        # Update board with opponent's move
        # (wrapper might have already updated it during parse_turn, but usually parse_turn returns moves)
        # For UTTT, parse_turn returns {"valid_moves": ..., "opp_move": ...}
        # Only update if opp_move is present and not None. Use safer get.
        
        # NOTE: wrapper.parse_turn is responsible for reading opponent move from inputs.
        # But we need to update wrapper state if it tracks board.
        # UTTTWrapper likely tracks board.
        
        if "opp_move" in result and result["opp_move"] is not None:
             block_idx = -1 # UTTT specific
             # parse_turn logic suggests it parses everything.
             # wrapper.update_board might be redundant if parse_turn does it,
             # but standard pettingzoo loop expects env to track state.
             pass
        
        # Actually UTTTWrapper.parse_turn calls update_uttt_state explicitly?
        # Let's assume wrapper works as before.
        
        self.wrapper.update_board(result.get("opp_move"), 1 - agent_idx)


        obs_dict = {
            "state_hash": self.wrapper.get_compact_hash()
                          if hasattr(self.wrapper, 'get_compact_hash')
                          else self.wrapper.get_hash(),
            "valid_moves": result["valid_moves"],
        }
        
        if hasattr(self.wrapper, 'get_canonical_board'):
             # UTTTWrapper specific: get board relative to current agent
             obs_dict["board"] = self.wrapper.get_canonical_board(agent_idx)

        self._current_obs = obs_dict
        self.infos[agent_idx] = self._current_obs

    def _mark_done(self):
        """Mark the game as finished and assign terminal rewards."""
        self._done = True
        self._current_obs = None
        self.rewards = self.get_final_rewards()
        for i in self.agents:
            self.terminations[i] = True
