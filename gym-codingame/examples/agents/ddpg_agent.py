import collections
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
GAMMA = 0.99
TAU = 0.005
LR_ACTOR = 1e-4
LR_CRITIC = 1e-3
MEMORY_SIZE = 10000
NOISE_SIGMA = 0.2
NOISE_THETA = 0.15

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Noise process
# ---------------------------------------------------------------------------
class OUNoise:
    def __init__(self, size, mu=0.0, theta=NOISE_THETA, sigma=NOISE_SIGMA):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.state = np.copy(self.mu)

    def reset(self):
        self.state = np.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state

# ---------------------------------------------------------------------------
# Actor & Critic Networks
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        return x

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------
Transition = collections.namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = collections.deque(maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# ---------------------------------------------------------------------------
# DDPG Agent
# ---------------------------------------------------------------------------
class DDPGAgent:
    def __init__(self, state_dim, action_dim, device_override=None):
        global device
        if device_override:
            device = device_override

        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_target = Actor(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)
        
        self.memory = ReplayBuffer(MEMORY_SIZE)
        self.noise = OUNoise(action_dim)
        
        self.steps_done = 0

    def select_action(self, state_vec, valid_moves, training=True):
        self.steps_done += 1
        state = torch.tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
        
        self.actor.eval()
        with torch.no_grad():
            cont_action = self.actor(state).cpu().numpy()[0]
        self.actor.train()
        
        if training:
            noise = self.noise.sample()
            cont_action += noise
            cont_action = np.clip(cont_action, -1, 1)
            
        # Masked Argmax
        masked_scores = np.full_like(cont_action, -1e9)
        valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
        
        if not valid_indices:
            # Fallback if no valid moves (shouldn't happen)
            return 0, cont_action
            
        masked_scores[valid_indices] = cont_action[valid_indices]
        discrete_action = np.argmax(masked_scores)
        
        return discrete_action, cont_action

    def update_model(self):
        if len(self.memory) < BATCH_SIZE:
            return None
            
        transitions = self.memory.sample(BATCH_SIZE)
        batch = Transition(*zip(*transitions))
        
        state_batch = torch.tensor(np.stack(batch.state), dtype=torch.float32, device=device)
        action_batch = torch.tensor(np.stack(batch.action), dtype=torch.float32, device=device)
        reward_batch = torch.tensor(np.array(batch.reward), dtype=torch.float32, device=device).unsqueeze(1)
        next_states = [s if s is not None else np.zeros(self.state_dim) for s in batch.next_state]
        next_state_batch = torch.tensor(np.stack(next_states), dtype=torch.float32, device=device)
        done_batch = torch.tensor(np.array(batch.done), dtype=torch.float32, device=device).unsqueeze(1)
        
        # Critic Update
        with torch.no_grad():
            next_actions = self.actor_target(next_state_batch)
            target_Q = self.critic_target(next_state_batch, next_actions)
            target_Q = reward_batch + (GAMMA * target_Q * (1 - done_batch))
            
        current_Q = self.critic(state_batch, action_batch)
        critic_loss = F.mse_loss(current_Q, target_Q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Actor Update
        actor_actions = self.actor(state_batch)
        actor_loss = -self.critic(state_batch, actor_actions).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Soft Updates
        for target_param, local_param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(TAU * local_param.data + (1.0 - TAU) * target_param.data)
        for target_param, local_param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(TAU * local_param.data + (1.0 - TAU) * target_param.data)
            
        return critic_loss.item(), actor_loss.item()
    
    def save(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict()
        }, path)
        
    def load(self, path):
        checkpoint = torch.load(path, map_location=device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        # Also sync target nets
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

# ---------------------------------------------------------------------------
# Frozen Agent (Opponent)
# ---------------------------------------------------------------------------
class FrozenDDPGAgent:
    def __init__(self, state_dim, action_dim, path=None, model_dict=None, device_override=None):
        global device
        if device_override:
            device = device_override
            
        self.actor = Actor(state_dim, action_dim).to(device)
        if path:
            checkpoint = torch.load(path, map_location=device)
            self.actor.load_state_dict(checkpoint['actor'])
        elif model_dict:
            self.actor.load_state_dict(model_dict)
        self.actor.eval()

    def select_action(self, state_vec, valid_moves, training=False):
        # Deterministic selection for frozen agents usually
        state = torch.tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            cont_action = self.actor(state).cpu().numpy()[0]
            
        masked_scores = np.full_like(cont_action, -1e9)
        valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
        
        if not valid_indices:
            return 0, cont_action

        masked_scores[valid_indices] = cont_action[valid_indices]
        discrete_action = np.argmax(masked_scores)
        
        return discrete_action, cont_action
