import math
import collections
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from .utils import SumTree

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 256
GAMMA = 0.95
LR = 2e-5
ADAM_EPS = 1.5e-4
MEMORY_SIZE = 8000 
MIN_MEMORY_SIZE = 500
TARGET_UPDATE = 2000
NOISY_STD = 0.7

# Distributional (C51)
V_MIN = -10.0
V_MAX = 10.0
ATOM_SIZE = 51

# Multi-step
N_STEP = 4

# PER
ALPHA = 0.6
BETA_START = 0.4
BETA_FRAMES = 100000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Replay Buffer (PER + N-step)
# ---------------------------------------------------------------------------
class RainbowReplayBuffer:
    def __init__(self, capacity, n_step=N_STEP, gamma=GAMMA):
        self.capacity = capacity
        self.tree = SumTree(capacity)
        self.n_step = n_step
        self.gamma = gamma
        self.n_step_buffer = collections.deque(maxlen=n_step)

    def _get_n_step_info(self, n_step_buffer, gamma):
        """Calculate n_step reward and next state."""
        # transition: (state, action, reward, next_state, done)
        reward, next_state, done = n_step_buffer[-1][2], n_step_buffer[-1][3], n_step_buffer[-1][4]

        # Accumulate reward backwards
        for transition in reversed(list(n_step_buffer)[:-1]):
            r, n_s, d = transition[2], transition[3], transition[4]
            reward = r + gamma * reward * (1 - d)
            # If intermediate step is done, next_state is essentially terminal for that sequence
            if d:
                next_state, done = n_s, d

        return reward, next_state, done

    def push(self, state, action, reward, next_state, done):
        transition = (state, action, reward, next_state, done)
        self.n_step_buffer.append(transition)

        if len(self.n_step_buffer) < self.n_step:
            return

        # Pop the oldest transition and calculate n-step return
        reward, next_state, done = self._get_n_step_info(self.n_step_buffer, self.gamma)
        state, action = self.n_step_buffer[0][:2]
        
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
# Noisy Linear Layer
# ---------------------------------------------------------------------------
class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=NOISY_STD):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.Tensor(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.Tensor(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.Tensor(out_features))
        self.bias_sigma = nn.Parameter(torch.Tensor(out_features))
        self.register_buffer('bias_epsilon', torch.Tensor(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def _scale_noise(self, size):
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, input):
        if self.training:
            return F.linear(input, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                            self.bias_mu + self.bias_sigma * self.bias_epsilon)
        else:
            return F.linear(input, self.weight_mu, self.bias_mu)

# ---------------------------------------------------------------------------
# Rainbow Network (Dueling + Noisy + Distributional)
# ---------------------------------------------------------------------------
class RainbowDQN(nn.Module):
    def __init__(self, in_dim, action_dim, atom_size, support):
        super(RainbowDQN, self).__init__()
        self.in_dim = in_dim
        self.action_dim = action_dim
        self.atom_size = atom_size
        self.support = support

        # Feature extractor
        self.feature_layer = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
        )

        # Advantage stream (Noisy)
        self.advantage_hidden = NoisyLinear(256, 256)
        self.advantage_layer = NoisyLinear(256, action_dim * atom_size)

        # Value stream (Noisy)
        self.value_hidden = NoisyLinear(256, 256)
        self.value_layer = NoisyLinear(256, atom_size)

    def forward(self, x):
        dist = self.dist(x)
        # Calculate Q value from distribution: sum_i z_i * p_i(s, a)
        q = torch.sum(dist * self.support, dim=2)
        return q

    def dist(self, x):
        x = x.view(x.size(0), -1)
        feature = self.feature_layer(x)

        adv_hid = F.relu(self.advantage_hidden(feature))
        val_hid = F.relu(self.value_hidden(feature))
        
        advantage = self.advantage_layer(adv_hid).view(-1, self.action_dim, self.atom_size)
        value = self.value_layer(val_hid).view(-1, 1, self.atom_size)

        # Dueling combination: Q = V + (A - mean(A))
        q_atoms = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        dist = F.softmax(q_atoms, dim=-1)
        dist = dist.clamp(min=1e-3) # Avoid 0 for log
        
        return dist
    
    def reset_noise(self):
        self.advantage_hidden.reset_noise()
        self.advantage_layer.reset_noise()
        self.value_hidden.reset_noise()
        self.value_layer.reset_noise()

# ---------------------------------------------------------------------------
# Rainbow Agent
# ---------------------------------------------------------------------------
class RainbowAgent:
    def __init__(self, action_space_n, in_dim=18, device_override=None):
        global device
        if device_override:
            device = device_override
            
        self.action_space_n = action_space_n
        self.in_dim = in_dim
        
        self.support = torch.linspace(V_MIN, V_MAX, ATOM_SIZE).to(device)
        
        self.policy_net = RainbowDQN(in_dim, action_space_n, ATOM_SIZE, self.support).to(device)
        self.target_net = RainbowDQN(in_dim, action_space_n, ATOM_SIZE, self.support).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR, eps=ADAM_EPS)
        self.optimizer = optim.SGD(self.policy_net.parameters(), lr=LR*100, momentum=0.9, nesterov=True)
        # self.optimizer = optim.Adadelta(self.policy_net.parameters())
        # self.optimizer = optim.Adadelta(self.policy_net.parameters())

        self.memory = RainbowReplayBuffer(MEMORY_SIZE, n_step=N_STEP, gamma=GAMMA)
        
        self.steps_done = 0
        self.beta = BETA_START

    def select_action(self, obs_board, valid_moves, training=True):
        # No epsilon-greedy needed due to Noisy Nets
        with torch.no_grad():
            state = torch.tensor(obs_board, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = self.policy_net(state)
            
            # Mask invalid moves
            mask = torch.full((1, self.action_space_n), -float('inf'), device=device)
            # Check if valid_moves is indices or mask
            # The league script passes a binary mask (0s and 1s) usually.
            # But wait, looking at my dqn_agent.py:
            # valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            # My logic in play_uttt_rainbow.py was: mask[0, valid_moves] = 0
            # That implies valid_moves was a list of indices there?
            # Let's check play_uttt_rainbow.py usage:
            # valid_moves = obs["valid_moves"] -> In gym-codingame wrapper this is usually indices.
            # BUT in tictactoe_v3, action_mask is a binary 1/0 array.
            
            # So I need to adapt based on what tictactoe_v3 gives, which is binary mask.
            # DDPG/DQN agents handle binary mask.
            
            # Binary mask to indices:
            # valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            
            if hasattr(valid_moves, "__len__") and len(valid_moves) == self.action_space_n:
                 # It's likely a binary mask
                 valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            else:
                 # It's likely a list of indices
                 valid_indices = valid_moves

            if not valid_indices:
                return 0 # Fallback

            mask[0, valid_indices] = 0
            masked_q = q_values + mask
            
            return masked_q.argmax(1).item()

    def update_model(self):
        if self.memory.size() < MIN_MEMORY_SIZE:
            return None
        
        # Increase Beta
        self.beta = min(1.0, self.beta + (1.0 - BETA_START) / BETA_FRAMES)
        
        batch, idxs, weights = self.memory.sample(BATCH_SIZE, self.beta)
        
        state_batch = torch.tensor(np.stack([x[0] for x in batch]), dtype=torch.float32, device=device)
        action_batch = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
        reward_batch = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=device)
        next_state_batch = torch.tensor(np.stack([x[3] if x[3] is not None else np.zeros(self.in_dim) for x in batch]), dtype=torch.float32, device=device)
        done_batch = torch.tensor([x[4] for x in batch], dtype=torch.float32, device=device)
        weights_batch = torch.tensor(weights, dtype=torch.float32, device=device)

        # Categorical Algorithm (Distributional)
        delta_z = float(V_MAX - V_MIN) / (ATOM_SIZE - 1)

        with torch.no_grad():
            # Double DQN: Use policy net to select action, target net to evaluate distribution
            
            # 1. Select best action in next state using Policy Net
            next_dist_policy = self.policy_net.dist(next_state_batch)
            next_action = (next_dist_policy * self.support).sum(2).argmax(1) # Argmax Q
            
            # 2. Get distribution for that action using Target Net
            next_dist_target = self.target_net.dist(next_state_batch)
            next_dist = next_dist_target[range(BATCH_SIZE), next_action]
            
            t_z = reward_batch.unsqueeze(1) + (1 - done_batch.unsqueeze(1)) * (GAMMA ** N_STEP) * self.support.unsqueeze(0)
            t_z = t_z.clamp(min=V_MIN, max=V_MAX)
            
            b = (t_z - V_MIN) / delta_z
            l = b.floor().long()
            u = b.ceil().long()
            
            # Distribute probability
            m = torch.zeros(BATCH_SIZE, ATOM_SIZE).to(device)
            offset = torch.linspace(0, (BATCH_SIZE - 1) * ATOM_SIZE, BATCH_SIZE).long().unsqueeze(1).expand(BATCH_SIZE, ATOM_SIZE).to(device)

            next_dist_probs = next_dist # (Batch, Atom)

            # m_l += p(x_{t+1}) * (u - b)
            m.view(-1).index_add_(0, (l + offset).view(-1), (next_dist_probs * (u.float() - b)).view(-1))
            # m_u += p(x_{t+1}) * (b - l)
            m.view(-1).index_add_(0, (u + offset).view(-1), (next_dist_probs * (b - l.float())).view(-1))
            
        # Current distribution
        dist = self.policy_net.dist(state_batch)
        log_p = torch.log(dist[range(BATCH_SIZE), action_batch])
        
        # Cross Entropy Loss
        # Element-wise loss for PER
        element_wise_loss = -(m * log_p).sum(1)
        
        loss = (element_wise_loss * weights_batch).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities
        loss_for_priorities = element_wise_loss.detach().cpu().numpy()
        self.memory.update_priorities(idxs, loss_for_priorities + 1e-6)
        
        # Reset noise
        self.policy_net.reset_noise()
        self.target_net.reset_noise()
        
        return loss.item()
    
    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)
        
    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=device))
        self.target_net.load_state_dict(self.policy_net.state_dict())

# ---------------------------------------------------------------------------
# Frozen Rainbow Agent (Opponent)
# ---------------------------------------------------------------------------
class FrozenRainbowAgent:
    def __init__(self, action_space_n, in_dim=18, path=None, model_dict=None, device_override=None):
        global device
        if device_override:
            device = device_override
            
        self.action_space_n = action_space_n
        self.in_dim = in_dim
        self.support = torch.linspace(V_MIN, V_MAX, ATOM_SIZE).to(device)
        
        self.policy_net = RainbowDQN(in_dim, action_space_n, ATOM_SIZE, self.support).to(device)
        
        if path:
            self.policy_net.load_state_dict(torch.load(path, map_location=device))
        elif model_dict:
            self.policy_net.load_state_dict(model_dict)
            
        self.policy_net.eval()
        
        # Noisy nets in eval mode remove noise automatically if implemented correctly
        # My NoisyLinear implementation checks self.training.

    def select_action(self, obs_board, valid_moves, training=False):
        # Always greedy (argmax Q)
        with torch.no_grad():
            state = torch.tensor(obs_board, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = self.policy_net(state)
            
            mask = torch.full((1, self.action_space_n), -float('inf'), device=device)
            
            if hasattr(valid_moves, "__len__") and len(valid_moves) == self.action_space_n:
                 valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
            else:
                 valid_indices = valid_moves

            if not valid_indices:
                return 0

            mask[0, valid_indices] = 0
            masked_q = q_values + mask
            
            return masked_q.argmax(1).item()
