"""Generic League Training for PettingZoo Tic-Tac-Toe.

Usage:
    python examples/play_league.py --agent [dqn|ddpg|rainbow] --run_name [name]

Trains a main agent against a growing pool of past versions (league).
Tracks ELO and logs to TensorBoard.
"""

import collections
import numpy as np
import random
import os
import copy
import sys
import torch
import argparse
from pettingzoo.classic import tictactoe_v3

# Add examples/ to sys.path to find agents module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.agents.dqn_agent import DQNAgent, FrozenDQNAgent, TARGET_UPDATE as DQN_TARGET_UPDATE
from examples.agents.ddpg_agent import DDPGAgent, FrozenDDPGAgent
from examples.agents.rainbow_agent import RainbowAgent, FrozenRainbowAgent, TARGET_UPDATE as RAINBOW_TARGET_UPDATE
from examples.agents.sac_agent import SACAgent, FrozenSACAgent
from examples.agents.iqn_agent import IQNAgent, FrozenIQNAgent
from examples.agents.utils import RandomAgent
from examples.agents.elo import EloRating

# ---------------------------------------------------------------------------
# Hyperparameters & Constants
# ---------------------------------------------------------------------------
WIN_RATE_THRESHOLD = 0.8
WIN_RATE_WINDOW = 1000
CHECKPOINT_BASE_DIR = "./checkpoints_league"
LOG_DIR_BASE = "./runs"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_agent_classes(agent_type):
    if agent_type == 'dqn':
        return DQNAgent, FrozenDQNAgent
    elif agent_type == 'ddpg':
        return DDPGAgent, FrozenDDPGAgent
    elif agent_type == 'rainbow':
        return RainbowAgent, FrozenRainbowAgent
    elif agent_type == 'sac':
        return SACAgent, FrozenSACAgent
    elif agent_type == 'iqn':
        return IQNAgent, FrozenIQNAgent
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

def create_agent(agent_class, state_dim, action_dim):
    # Constructor signatures differ slightly or handled by **kwargs if cleaner options used
    # But here we know the specific classes.
    if agent_class in [DQNAgent, DDPGAgent, SACAgent, IQNAgent]:
        return agent_class(state_dim, action_dim)
    elif agent_class == RainbowAgent:
        return agent_class(action_dim, in_dim=state_dim)
    return agent_class(state_dim, action_dim) # Fallback

def create_frozen_agent(frozen_class, state_dim, action_dim, model_dict):
    if frozen_class in [FrozenDQNAgent, FrozenDDPGAgent, FrozenSACAgent, FrozenIQNAgent]:
        return frozen_class(state_dim, action_dim, model_dict=model_dict)
    elif frozen_class == FrozenRainbowAgent:
        return frozen_class(action_dim, in_dim=state_dim, model_dict=model_dict)
    return frozen_class(state_dim, action_dim, model_dict=model_dict)

def main():
    parser = argparse.ArgumentParser(description="League Training")
    parser.add_argument("--agent", type=str, required=True, choices=['dqn', 'ddpg', 'rainbow', 'sac', 'iqn'], help="Agent type to train")
    parser.add_argument("--run_name", type=str, default="default", help="Suffix for run name")
    parser.add_argument("--episodes", type=int, default=50_000, help="Number of episodes")
    args = parser.parse_args()

    agent_type = args.agent
    run_name = args.run_name
    
    unique_run_name = f"{agent_type}_{run_name}"
    checkpoint_dir = os.path.join(CHECKPOINT_BASE_DIR, unique_run_name)
    log_dir = os.path.join(LOG_DIR_BASE, f"league_{unique_run_name}")

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # TensorBoard
    writer = None
    try:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logging → {log_dir}")
    except ImportError:
        print("tensorboardX not found")

    # Env Setup
    env = tictactoe_v3.env()
    state_dim = 18
    action_dim = 9

    # Agent Classes
    AgentClass, FrozenAgentClass = get_agent_classes(agent_type)

    # Initialize Main Agent
    main_agent = create_agent(AgentClass, state_dim, action_dim)
    
    # League Pool
    opponent_pool = [("Random", RandomAgent(action_dim))]
    
    # ELO Tracking
    elo = EloRating(k_factor=32, initial_rating=1000)
    elo.set_rating("Main", 1200)
    elo.set_rating("Random", 800)
    
    win_history = collections.deque(maxlen=WIN_RATE_WINDOW)
    frozen_count = 0
    
    print(f"Starting {agent_type.upper()} League Training ({args.episodes} episodes)...")
    
    current_win_rate_threshold = WIN_RATE_THRESHOLD

    for i_episode in range(args.episodes):
        env.reset()

        # Pick opponent
        if len(opponent_pool) > 1 and random.random() < 0.6:
            opp_name, opponent = opponent_pool[-1]
        else:
            opp_name, opponent = random.choice(opponent_pool)
        
        is_main_p0 = random.random() < 0.5
        
        target_agent_name = env.agents[0] if is_main_p0 else env.agents[1]
        opp_agent_name = env.agents[1] if is_main_p0 else env.agents[0]
        
        agents_map = {
            target_agent_name: main_agent,
            opp_agent_name: opponent
        }

        last_obs = {a: None for a in env.possible_agents}
        last_action = {a: None for a in env.possible_agents} 
        episode_rewards = {a: 0 for a in env.possible_agents}
        
        for agent_name in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            done = termination or truncation
            
            episode_rewards[agent_name] += reward
            
            if observation is not None:
                obs_vec = observation['observation'].flatten()
                mask = observation['action_mask']
            else:
                obs_vec = None
                mask = None

            # Train Main Agent
            if agent_name == target_agent_name:
                if last_obs[agent_name] is not None and last_action[agent_name] is not None:
                    s = last_obs[agent_name]
                    a = last_action[agent_name]
                    ns = obs_vec if obs_vec is not None else None
                    r = reward
                    d = 1 if done else 0
                    
                    if hasattr(main_agent, "memory"):
                        main_agent.memory.push(s, a, r, ns, d)
                        
                        loss = main_agent.update_model()
                        if writer and loss is not None:
                            if isinstance(loss, tuple): # DDPG
                                writer.add_scalar("Loss/Critic", loss[0], main_agent.steps_done)
                                writer.add_scalar("Loss/Actor", loss[1], main_agent.steps_done)
                            elif isinstance(loss, dict): # SAC
                                for k, v in loss.items():
                                    writer.add_scalar(f"Loss/{k}", v, main_agent.steps_done)
                            else:
                                writer.add_scalar("Loss/Value", loss, main_agent.steps_done)
                        
                        # Target Update
                        target_update_freq = 1000
                        if agent_type == 'dqn': target_update_freq = DQN_TARGET_UPDATE
                        elif agent_type == 'rainbow': target_update_freq = RAINBOW_TARGET_UPDATE
                        
                        if hasattr(main_agent, "steps_done") and main_agent.steps_done % target_update_freq == 0:
                             if hasattr(main_agent, "update_target"):
                                 main_agent.update_target()
                             elif hasattr(main_agent, "target_net"):
                                 main_agent.target_net.load_state_dict(main_agent.policy_net.state_dict())

            if done:
                env.step(None)
                continue
                
            if mask is not None and np.sum(mask) == 0:
                env.step(None)
                continue
            
            # Select Action
            current_agent = agents_map[agent_name]
            is_training = (current_agent == main_agent)
            
            if isinstance(current_agent, (DDPGAgent, FrozenDDPGAgent)):
                act_int, act_cont = current_agent.select_action(obs_vec, mask, training=is_training)
                stored_action = act_cont # DDPG stores continuous
            elif isinstance(current_agent, (SACAgent, FrozenSACAgent, IQNAgent, FrozenIQNAgent)):
                act_int = current_agent.select_action(obs_vec, mask, training=is_training)
                stored_action = act_int
            else:
                act_int = current_agent.select_action(obs_vec, mask, training=is_training)
                stored_action = act_int # DQN stores discrete

            if agent_name == target_agent_name:
                last_obs[agent_name] = obs_vec
                last_action[agent_name] = stored_action
            
            env.step(act_int)

        # End of Episode
        main_reward = episode_rewards[target_agent_name]
        
        # ELO Update
        # Win=1, Loss=0, Draw=0.5
        score_main = 0.5
        if main_reward > 0: score_main = 1.0
        elif main_reward < 0: score_main = 0.0
        
        # If opponent not in ELO (e.g. frozen but not tracked? we should track frozen)
        if opp_name not in elo.ratings:
             elo.set_rating(opp_name, 1200) # Default
             
        new_rating_main, new_rating_opp = elo.update("Main", opp_name, score_main)
        
        # Win Rate Tracking (Binary)
        win_binary = 1 if main_reward > 0 else 0
        win_history.append(win_binary)
        win_rate = sum(win_history) / len(win_history) if len(win_history) > 0 else 0
        
        if writer:
            writer.add_scalar("League/WinRate", win_rate, i_episode)
            writer.add_scalar("League/ELO_Main", new_rating_main, i_episode)
            writer.add_scalar("League/ELO_Opponent", new_rating_opp, i_episode)
            writer.add_scalar("League/PoolSize", len(opponent_pool), i_episode)
            
            if hasattr(main_agent, "epsilon"):
                writer.add_scalar("League/Epsilon", main_agent.epsilon, i_episode)
            elif hasattr(main_agent, "beta"): # Rainbow/PER
                writer.add_scalar("League/Beta", main_agent.beta, i_episode)

            if agent_type == 'rainbow':
                pol = main_agent.policy_net
                for n, l in [("Adv_Hidden", pol.advantage_hidden), ("Adv_Out", pol.advantage_layer), ("Val_Hidden", pol.value_hidden), ("Val_Out", pol.value_layer)]:
                    writer.add_scalar(f"Noisy/{n}_mu", l.weight_mu.abs().mean().item(), i_episode); writer.add_scalar(f"Noisy/{n}_sigma", l.weight_sigma.abs().mean().item(), i_episode)

        if (i_episode + 1) % 100 == 0:
            print(f"Ep {i_episode+1:>4d} | WR: {win_rate:.2f} | ELO: {new_rating_main:.0f} | Opp: {opp_name} ({new_rating_opp:.0f})")

        # Freeze Logic
        if len(win_history) >= WIN_RATE_WINDOW and win_rate >= current_win_rate_threshold:
            print(f"!!! FREEZING AGENT (WR {win_rate:.2f} >= {current_win_rate_threshold}) !!!")
            # current_win_rate_threshold -= 0.05

            print(f"!!! NEW THRESHOLD {current_win_rate_threshold:.2f} !!!")

            print("Resetting exploration")
            if hasattr(main_agent, "noise"): main_agent.noise.reset()
            if hasattr(main_agent, "reset_noise"): main_agent.reset_noise() # Rainbow
            
            frozen_count += 1
            frozen_name = f"Frozen_v{frozen_count}"
            filename = f"{frozen_name}.pth"
            path = os.path.join(checkpoint_dir, filename)
            
            main_agent.save(path)
            
            # Create Frozen Copy
            model_dict = None
            if hasattr(main_agent, "policy_net"):
                model_dict = copy.deepcopy(main_agent.policy_net.state_dict())
            elif hasattr(main_agent, "actor"):
                model_dict = copy.deepcopy(main_agent.actor.state_dict())
            
            new_opponent = create_frozen_agent(FrozenAgentClass, state_dim, action_dim, model_dict)
            opponent_pool.append((frozen_name, new_opponent))
            
            # Initialize ELO for frozen agent (inherit from Main)
            elo.set_rating(frozen_name, elo.get_rating("Main"))
            
            # Reset history
            win_history.clear()
            print(f"Pool size: {len(opponent_pool)}. History reset.")

    # Save Final Model
    final_path = os.path.join(checkpoint_dir, "final_agent.pth")
    main_agent.save(final_path)
    print(f"Final model saved to {final_path}")

    if writer: writer.close()
    env.close()

if __name__ == "__main__":
    main()
