"""Human vs Trained Agent (PettingZoo Tic-Tac-Toe).

Plays against a trained agent loaded from a checkpoint.
Usage:
    uv run python examples/play_human_vs_agent.py --agent [dqn|ddpg|rainbow] --model_path [path/to/model.pth]
"""

import argparse
import sys
import os
import random
import torch
import numpy as np
from pettingzoo.classic import tictactoe_v3

# Add examples/ to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.agents.dqn_agent import FrozenDQNAgent
from examples.agents.ddpg_agent import FrozenDDPGAgent
from examples.agents.rainbow_agent import FrozenRainbowAgent

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_frozen_agent_class(agent_type):
    if agent_type == 'dqn':
        return FrozenDQNAgent
    elif agent_type == 'ddpg':
        return FrozenDDPGAgent
    elif agent_type == 'rainbow':
        return FrozenRainbowAgent
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

class HumanAgent:
    def select_action(self, obs, valid_moves, training=False):
        valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
        print(f"Valid moves: {valid_indices}")
        
        while True:
            try:
                inp = input("Enter move (0-8): ")
                if inp.lower() in ['q', 'quit', 'exit']:
                    sys.exit(0)
                action = int(inp)
                if action in valid_indices:
                    return action
                else:
                    print(f"Invalid move. Choose from {valid_indices}.")
            except ValueError:
                print("Please enter a number.")

def print_board(obs, agent_name):
    """Prints the board from the observation array.
    
    PettingZoo TTT v3 Observation: (3, 3, 2)
    - Plane 0: Marks of 'agent_name' (Self)
    - Plane 1: Marks of Opponent
    """
    board = [str(i) for i in range(9)]
    
    # Obs is (3, 3, 2)
    self_marks = obs[:, :, 0].flatten()
    opp_marks = obs[:, :, 1].flatten()
    
    # Determine symbols
    # We display 'X' for Player 1 and 'O' for Player 2
    # If agent_name is P1, Self=X, Opp=O
    # If agent_name is P2, Self=O, Opp=X
    
    if agent_name == "player_1":
        self_char = 'X'
        opp_char = 'O'
    else:
        self_char = 'O'
        opp_char = 'X'
    
    for i in range(9):
        if self_marks[i] == 1:
            board[i] = self_char
        elif opp_marks[i] == 1:
            board[i] = opp_char
            
    print("\n-------")
    for i in range(0, 9, 3):
        print(f"|{board[i]}|{board[i+1]}|{board[i+2]}|")
        print("-------")

def main():
    parser = argparse.ArgumentParser(description="Play against a trained agent")
    parser.add_argument("--agent", type=str, required=True, choices=['dqn', 'ddpg', 'rainbow'], help="Agent type")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .pth model file")
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model path '{args.model_path}' does not exist.")
        return

    # TTT Dimensions
    state_dim = 18
    action_dim = 9
    
    # Load Agent
    print(f"Loading {args.agent.upper()} agent from {args.model_path}...")
    FrozenClass = get_frozen_agent_class(args.agent)
    
    # Handling specific constructor args
    # DQN/DDPG: state_dim, action_dim
    # Rainbow: action_dim, in_dim=state_dim
    
    try:
        if args.agent == 'rainbow':
            # Rainbow requires in_dim
            ai_agent = FrozenClass(action_dim, in_dim=state_dim, path=args.model_path)
            print(f"Loaded Rainbow agent from {args.model_path}")
        else:
            # DQN/DDPG
            ai_agent = FrozenClass(state_dim, action_dim, path=args.model_path)
            print(f"Loaded {args.agent.upper()} agent from {args.model_path}")
            
    except Exception as e:
        print(f"Failed to load agent: {e}")
        return

    human_agent = HumanAgent()
    
    # Env
    env = tictactoe_v3.env()
    
    while True:
        print("\n" + "="*30)
        print("NEW GAME - You are playing against AI")
        print("="*30)
        
        env.reset()
        
        # Randomize roles
        # possible_agents is fixed ['player_1', 'player_2']
        all_agents = env.possible_agents[:]
        human_player = random.choice(all_agents)
        # The other one is AI
        ai_player = [a for a in all_agents if a != human_player][0]
        
        human_symbol = 'X' if human_player == 'player_1' else 'O'
        ai_symbol = 'X' if ai_player == 'player_1' else 'O'
        
        print(f"You represent: {human_player} ({human_symbol})")
        print(f"AI represents: {ai_player} ({ai_symbol})")
        
        agents_map = {
            human_player: human_agent,
            ai_player: ai_agent
        }
        
        episode_rewards = {a: 0 for a in env.possible_agents}
        
        for agent_name in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            
            # Accumulate rewards
            episode_rewards[agent_name] += reward
            
            done = termination or truncation
            
            if done:
                env.step(None)
                continue
            
            obs_raw = observation['observation']
            obs_vec = obs_raw.flatten()
            mask = observation['action_mask']
            
            # On Human Turn: Show Board & Ask Input
            if agent_name == human_player:
                print_board(obs_raw, agent_name)
                print(f"\nYour Turn ({human_symbol}):")
                action = human_agent.select_action(obs_vec, mask)
            else:
                # AI Turn: Just select action
                # print(f"\nAI Turn ({ai_symbol})...")
                action = ai_agent.select_action(obs_vec, mask)
                
            env.step(action)
            
            # If AI just moved, we will see the board next turn (human turn)
            # or at end of game.
                 
        # Final board - Game Over
        print("\nGAME OVER")
        
        human_r = episode_rewards[human_player]
        if human_r > 0:
            print(f"YOU WIN! ({human_r})")
        elif human_r < 0:
            print(f"YOU LOSE! ({human_r})")
        else:
            print("DRAW!")
            
        retry = input("Play again? (y/n): ")
        if retry.lower() != 'y':
            break

    env.close()

if __name__ == "__main__":
    main()
