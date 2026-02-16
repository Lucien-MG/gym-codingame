import gymnasium as gym
import numpy as np
from pettingzoo import ParallelEnv
from py4j.java_gateway import JavaGateway, GatewayParameters

class CodinGameEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "codingame_v0"}

    def __init__(self, game_name="UTTT", start_java_engine=False, java_jar_path=None, game_classpath=None):
        self.java_process = None
        self.game_name = game_name
        self.java_entry = None
        self.gateway = None
        
        # Store paths for restart
        self.java_jar_path = java_jar_path
        self.game_classpath = game_classpath
        
        if start_java_engine:
            self._start_java_engine()
        else:
             # Just connect if not starting
             self._connect_gateway()

        self.possible_agents = ["player_0"]
        if "UTTT" in game_name:
             self.possible_agents = ["player_0", "player_1"]
        
        self.agents = self.possible_agents[:]

        # Define spaces (Match Java Referee logic)
        self.action_spaces = {}
        self.observation_spaces = {}
        
        if "UTTT" in game_name:
             # 9x9 board = 81 actions
             for agent in self.possible_agents:
                 self.action_spaces[agent] = gym.spaces.Discrete(81)
                 # Observation is complex (dict), flattening for now or just keeping it consistent
                 # Java sends Map<String, Object>. We'll adapt in step/reset
                 # For now, placeholder box
                 self.observation_spaces[agent] = gym.spaces.Dict({
                     "board": gym.spaces.Box(low=0, high=2, shape=(81,), dtype=np.int32),
                     "macroBoard": gym.spaces.Box(low=-1, high=2, shape=(9,), dtype=np.int32),
                     "nextMacro": gym.spaces.Box(low=-1, high=2, shape=(2,), dtype=np.int32)
                 })
        else:
            # Skeleton
            # Action: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
            self.action_spaces = {agent: gym.spaces.Discrete(4) for agent in self.agents}
            
            # Observation: [playerX, playerY, targetX, targetY]
            # Assuming grid 10x10, so values are 0-9
            self.observation_spaces = {
                agent: gym.spaces.Box(low=0, high=10, shape=(4,), dtype=np.float64) 
                for agent in self.agents
            }
    def _connect_gateway(self):
        # Connect to Java Gateway
        from py4j.java_gateway import JavaGateway, GatewayParameters
        self.gateway = JavaGateway(
            gateway_parameters=GatewayParameters(port=25336, auto_convert=True)
        )
        try:
            self.java_entry = self.gateway.entry_point
            # self.java_entry.startRunner() # Handled by reset()
        except Exception as e:
            print("Failed to connect to Java Gateway.")
            if self.java_process:
                self.java_process.terminate()
            raise e

    def _start_java_engine(self):
        if not self.java_jar_path:
            raise ValueError("java_jar_path must be provided if start_java_engine is True")
        
        import subprocess
        import time
        import os
        
        classpath = []
        if self.java_jar_path:
             classpath.append(self.java_jar_path)
             
        if self.game_classpath:
             if isinstance(self.game_classpath, list):
                 classpath.extend(self.game_classpath)
             else:
                 classpath.append(self.game_classpath)

        # Check existence
        for cp in classpath:
            if not os.path.exists(cp):
                 print(f"Warning: Classpath entry not found: {cp}")

        cp_separator = ":" # Linux
        full_classpath = cp_separator.join(classpath)
        print(f"Starting Java Engine with classpath: {full_classpath}")
        
        # Ensure dummy view artifact exists
        try:
            view_dir = os.path.join(os.getcwd(), "src", "main", "resources", "view")
            os.makedirs(view_dir, exist_ok=True)
            demo_js = os.path.join(view_dir, "demo.js")
            if not os.path.exists(demo_js):
                with open(demo_js, 'w') as f:
                    f.write("// Dummy file to satisfy GameRunner\\n")
        except Exception as e:
            print(f"Warning: Could not create dummy view file: {e}")
        
        cmd = [
            "java", 
            "-Dorg.apache.commons.logging.Log=org.apache.commons.logging.impl.SimpleLog",
            "-Dorg.apache.commons.logging.simplelog.defaultlog=trace",
            "--add-opens", "java.base/java.lang=ALL-UNNAMED",
            "-cp", full_classpath, 
            "com.codingame.game.GymEntryPoint"
        ]
        
        print(f"DEBUG: Java Command: {' '.join(cmd)}")

        # stdout/stderr logs
        self.java_log_out = open("/tmp/java_engine_stdout.log", "w")
        self.java_log_err = open("/tmp/java_engine_stderr.log", "w")
        
        # Cleanup
        try:
            subprocess.run(["pkill", "-9", "-f", "com.codingame.game.GymEntryPoint"], 
                         stdout=subprocess.DEVNULL, 
                         stderr=subprocess.DEVNULL)
            
            # Cleanup renderer output to prevent FileAlreadyExistsException
            safe_tmp = "/tmp/codingame"
            if os.path.exists(safe_tmp):
                 subprocess.run(["rm", "-rf", safe_tmp], 
                              stdout=subprocess.DEVNULL, 
                              stderr=subprocess.DEVNULL)

            time.sleep(1) 
            # print("Cleaned up existing Java processes.")
        except Exception as e:
            print(f"Warning: Failed to cleanup Java processes: {e}")

        # Inherit stdout/stderr for debugging
        self.java_process = subprocess.Popen(cmd, stdout=self.java_log_out, stderr=self.java_log_err)
        time.sleep(2) # Wait for server to start
        
        self._connect_gateway()

    def reset(self, seed=None, options=None):
        import time # Ensure import inside if not at top
        
        self.agents = self.possible_agents[:]
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.rewards = {agent: 0 for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.state = {agent: None for agent in self.agents}
        observations = {agent: None for agent in self.agents}
        
        # Soft Reset Logic
        if self.java_process:
            # If we have an entry point, try soft reset
            try:
                if self.java_process.poll() is not None:
                     raise Exception("Java process died.")
                
                # Soft reset: Clear Bridge and Start New Runner
                if hasattr(self, 'java_entry') and self.java_entry:
                    self.java_entry.reset()
                    self.java_entry.startRunner()
                    time.sleep(0.1) 
                else:
                    raise Exception("No Java Entry Point.")
                    
            except Exception as e:
                # print(f"Soft reset failed ({e}). Hard restarting...")
                try:
                    self.java_process.terminate()
                    self.java_process.wait(timeout=3)
                except:
                    self.java_process.kill()
                    self.java_process.wait()
                self.java_process = None

        if self.java_process is None:
             self._start_java_engine()

        # Initial Observations
        for i, agent in enumerate(self.agents):
             try:
                 obs = self.java_entry.getObservation(i)
                 if obs == "GAMEOVER":
                      self.terminations[agent] = True
                      observations[agent] = np.zeros(1)
                 else:
                      observations[agent] = np.zeros(1) 
                      self.infos[agent] = {"raw_obs": obs}
             except Exception as e:
                 print(f"Error reading initial observation for {agent}: {e}")
                 self.terminations[agent] = True

        return observations, self.infos

    def step(self, actions):
        # Execute turn in Java
        # actions is dict {agent_name: action}
        if not actions:
             return {}, {}, {}, {}, {}
        
        # In this turn-based env, we might receive actions for one or both agents depending on how we model it?
        # But UTTT is strictly turn-based. PettingZoo AEC handles this better, but ParallelEnv is fine if we just apply the action for the current player.
        # Referee.step in Java handles "current player".
        
        # We need to find which agent is acting.
        # If we passed dictionary, just take the first one or the one that corresponds to current player?
        # For simplicity, if UTTT, we expect only one action from the current player or we take the first available.
        
    def step(self, actions):
        # Execute turn in Java
        if not actions:
             return {}, {}, {}, {}, {}
        
        agent_id = list(actions.keys())[0] 
        # action here is what we send to Java.
        # For UTTT, it expects "row col".
        # The Gym Agent should generate this string.
        # The example script should produce string actions.
        
        action_str = str(actions[agent_id])
        
        # Determine index
        idx = 0 if agent_id == "player_0" else 1
        
        self.java_entry.submitAction(idx, action_str)
        
        # Wait for next observation (next turn)
        # This blocks until the game engine sends inputs for the NEXT turn.
        
        # In a real game, if we submit an action, the engine processes it, 
        # checks validity, updates state, and then sends inputs to the next player.
        # So we should expect multiple getObservation calls roughly?
        
        # For this turn-based sync:
        # We submitted. Now we wait for the result.
        # The result includes observation for the NEXT agent to play?
        
        # BUT Gym step() returns coords for ALL agents usually?
        
        # Let's keep it simple: We submitted action.
        # We check observations for everyone.
        
        observations = {}
        rewards = {agent: 0.0 for agent in self.agents}
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: False for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        
        # Check observations
        for i, agent in enumerate(self.agents):
             obs_str = self.java_entry.getObservation(i)
             
             if obs_str == "GAMEOVER":
                 terminations[agent] = True
                 rewards[agent] = -1.0 # Penalize for crashing/invalid move
                 infos[agent] = {"raw_obs": "GAMEOVER"}
                 observations[agent] = np.zeros(1)
                 continue

             # Logic to detect game over based on obs_str (e.g. if it's null or specific message)
             # Bridge.getObservation blocks.
             # If game ends, Runner writes to Summary and players might receive specific end messages or just stop.
             
             observations[agent] = np.zeros(1)
             infos[agent] = {"raw_obs": obs_str}

        return observations, rewards, terminations, truncations, infos

    def close(self):
        try:
            self.gateway.shutdown()
        except:
            pass
            
        if self.java_process:
            print("Terminating Java Engine...")
            self.java_process.terminate()
            try:
                self.java_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print("Java Engine did not terminate. Killing...")
                self.java_process.kill()
                self.java_process.wait()
            print("Java Engine terminated.")
