import numpy as np
import random

# ---------------------------------------------------------------------------
# SumTree for PER
# ---------------------------------------------------------------------------
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.count = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)

        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
            
        if self.count < self.capacity:
            self.count += 1

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return (idx, self.tree[idx], self.data[dataIdx])

# ---------------------------------------------------------------------------
# Random Agent
# ---------------------------------------------------------------------------
class RandomAgent:
    def __init__(self, action_space_n=None):
        self.action_space_n = action_space_n
        
    def select_action(self, obs, valid_moves, training=False):
        # valid_moves can be a mask (0/1) or list of indices
        if hasattr(valid_moves, "__len__") and len(valid_moves) > 0:
             # Check if binary mask
             if all(x in [0, 1] for x in valid_moves) and len(valid_moves) > 9: # TTT is 9, UTTT is 81
                 valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
             elif all(x in [0, 1] for x in valid_moves) and len(valid_moves) == 9: # TTT
                 valid_indices = [i for i, v in enumerate(valid_moves) if v == 1]
             else:
                 valid_indices = valid_moves
        else:
             valid_indices = valid_moves
             
        if not valid_indices:
             return 0
             
        return random.choice(valid_indices)
