# agents/rl_agent.py
import numpy as np
import config
from collections import defaultdict

class QLearningAgent:
    """Agent Q‑learning tabulaire."""
    def __init__(self, action_space_size=6):
        self.q_table = defaultdict(lambda: np.zeros(action_space_size))
        self.action_space_size = action_space_size
        self.lr = config.LEARNING_RATE
        self.gamma = config.DISCOUNT_FACTOR
        self.epsilon = config.EXPLORATION_RATE
        self.epsilon_decay = config.EXPLORATION_DECAY
        self.epsilon_min = config.MIN_EXPLORATION_RATE
        self.last_transition = None

    def choose_action(self, state):
        """Sélection epsilon‑greedy."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_space_size)
        else:
            q_vals = self.q_table[state]
            # En cas d'égalité, choisir aléatoirement parmi les meilleures
            max_q = np.max(q_vals)
            actions_with_max = [a for a, q in enumerate(q_vals) if q == max_q]
            return np.random.choice(actions_with_max)

    def learn(self, state, action, reward, next_state, done):
        """Mise à jour de Q."""
        q_predict = self.q_table[state][action]
        if done:
            q_target = reward
        else:
            q_target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state][action] += self.lr * (q_target - q_predict)

    def decay_epsilon(self):
        """Réduire l'exploration."""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay