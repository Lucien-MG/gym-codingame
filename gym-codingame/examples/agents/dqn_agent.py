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
EPS_START = 1.0
EPS_END = 0.1
EPS_DECAY = 50000
TARGET_UPDATE = 1000
MEMORY_SIZE = 10000
LR = 1e-4

# PER
ALPHA = 0.6
BETA_START = 0.4
BETA_FRAMES = 100000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# SumTree for PER
# ---------------------------------------------------------------------------
from .utils import SumTree

# ---------------------------------------------------------------------------
# Replay Buffer (PER)
# ---------------------------------------------------------------------------
Transition = collections.namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class PERReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = SumTree(capacity)

    def push(self, state, action, reward, next_state, done):
        # Add with max priority initially
        max_p = np.max(self.tree.tree[-self.tree.capacity:])
        if max_p == 0:
            max_p = 1.0
            
        self.tree.add(max_p, (state, action, reward, next_state, done))

    def sample(self, batch_size, beta):
        batch = []
        idxs = []
        segment = self.tree.total() / batch_size
        priorities = []

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            (idx, p, data) = self.tree.get(s)
            
            if isinstance(data, int) and data == 0:
                 continue

            priorities.append(p)
            batch.append(data)
            idxs.append(idx)

        sampling_probabilities = np.array(priorities) / self.tree.total()
        is_weight = np.power(self.tree.count * sampling_probabilities, -beta)
        if is_weight.max() > 0:
            is_weight /= is_weight.max()
        else:
            is_weight = np.ones_like(is_weight)

        return batch, idxs, is_weight

    def update_priorities(self, idxs, priorities):
        for idx, p in zip(idxs, priorities):
            self.tree.update(idx, p)

    def size(self):
        return self.tree.count

# ---------------------------------------------------------------------------
# Q-Network
# ---------------------------------------------------------------------------
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, state_dim, action_dim, device_override=None):
        global device
        if device_override:
            device = device_override
            
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.policy_net = DQN(state_dim, action_dim).to(device)
        self.target_net = DQN(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.memory = PERReplayBuffer(MEMORY_SIZE)
        
        self.steps_done = 0
        self.beta = BETA_START
        self.epsilon = EPS_START

    def select_action(self, state_vec, valid_moves, training=True):
        self.steps_done += 1
        
        eps_threshold = EPS_END + (EPS_START - EPS_END) * \
            np.exp(-1. * self.steps_done / EPS_DECAY)
        
        self.epsilon = eps_threshold
            
        # Random action
        if training and random.random() < eps_threshold:
            valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            return random.choice(valid_indices)
        
        # Greedy action
        with torch.no_grad():
            state = torch.tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = self.policy_net(state)
            
            # Mask invalid moves
            mask = torch.full((1, self.action_dim), -float('inf'), device=device)
            valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            mask[0, valid_indices] = 0
            
            masked_q = q_values + mask
            return masked_q.max(1)[1].item()

    def update_model(self):
        if self.memory.size() < BATCH_SIZE:
            return None
        
        # Increase Beta
        self.beta = min(1.0, self.beta + (1.0 - BETA_START) / BETA_FRAMES)
            
        transitions, idxs, weights = self.memory.sample(BATCH_SIZE, beta=self.beta)
        batch = Transition(*zip(*transitions))
        
        state_batch = torch.tensor(np.stack(batch.state), dtype=torch.float32, device=device)
        action_batch = torch.tensor(np.array(batch.action), dtype=torch.long, device=device).unsqueeze(1)
        reward_batch = torch.tensor(np.array(batch.reward), dtype=torch.float32, device=device)
        done_batch = torch.tensor(np.array(batch.done), dtype=torch.float32, device=device).unsqueeze(1)
        weights_batch = torch.tensor(weights, dtype=torch.float32, device=device)
        
        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=device, dtype=torch.bool)
        non_final_next_states = torch.tensor(np.stack([s for s in batch.next_state if s is not None]), dtype=torch.float32, device=device)
        
        # Q(s, a)
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)
        
        # V(s') = max_a Q_target(s', a)
        next_state_values = torch.zeros(BATCH_SIZE, device=device)
        if len(non_final_next_states) > 0:
            next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0].detach()
            
        # Target = R + Gamma * V(s') * (1 - done)
        expected_state_action_values = (next_state_values.unsqueeze(1) * GAMMA * (1.0 - done_batch)) + reward_batch.unsqueeze(1)
        
        # Loss with weights
        # SmoothL1Loss with reduction='none' to get element-wise loss
        # FIX: expected_state_action_values is already (B, 1), state_action_values is (B, 1). No unsqueeze needed.
        loss_element_wise = F.smooth_l1_loss(state_action_values, expected_state_action_values, reduction='none')
        loss = (loss_element_wise.squeeze() * weights_batch).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()
        
        # Update Priorities
        loss_for_priorities = loss_element_wise.detach().cpu().numpy().squeeze()
        self.memory.update_priorities(idxs, loss_for_priorities + 1e-6)
        
        return loss.item()
    
    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)
        
    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=device))
        self.target_net.load_state_dict(self.policy_net.state_dict())

# ---------------------------------------------------------------------------
# Frozen Agent (Opponent)
# ---------------------------------------------------------------------------
class FrozenDQNAgent:
    def __init__(self, state_dim, action_dim, path=None, model_dict=None, device_override=None):
        global device
        if device_override:
            device = device_override
            
        self.action_dim = action_dim
        self.policy_net = DQN(state_dim, action_dim).to(device)
        if path:
            self.policy_net.load_state_dict(torch.load(path, map_location=device))
        elif model_dict:
            self.policy_net.load_state_dict(model_dict)
        self.policy_net.eval()

    def select_action(self, state_vec, valid_moves, training=False):
        # Always greedy
        with torch.no_grad():
            state = torch.tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = self.policy_net(state)
            
            mask = torch.full((1, self.action_dim), -float('inf'), device=device)
            valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            mask[0, valid_indices] = 0
            
            masked_q = q_values + mask
            return masked_q.max(1)[1].item()
