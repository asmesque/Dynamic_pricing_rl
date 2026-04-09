
import numpy as np

class QLearningAgent:
    def __init__(self, state_shape, n_actions, alpha=0.1, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, seed=42):
        """
        state_shape  : tuple e.g. (5,5,4,4) — dimensions of the Q-table
        n_actions    : number of price actions (5)
        alpha        : learning rate — how fast we update Q values (0.1 = slow & stable)
        gamma        : discount factor — how much we care about future profit (0.95 = a lot)
        epsilon      : exploration rate — start at 1.0 (fully random) and decay down
        epsilon_min  : never go below this (always explore a little)
        epsilon_decay: multiply epsilon by this after each episode (0.995 = slow decay)
        """
        self.n_actions     = n_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng           = np.random.default_rng(seed)

        # Q-table: initialized to small positive values
        # Shape: (5, 5, 4, 4, 5) = all states × all actions
        # We use 0.5 instead of 0 to encourage early exploration
        q_shape    = state_shape + (n_actions,)
        self.Q     = np.full(q_shape, 0.5)

        # History tracking for plots later
        self.rewards_history  = []
        self.profits_history  = []
        self.epsilon_history  = []
        self.q_mean_history   = []

    def select_action(self, state, greedy=False):
        """
        Epsilon-greedy action selection.

        greedy=False (training): 
            - flip a coin with probability epsilon
            - heads → random action (explore new prices)
            - tails → best known action (exploit what we learned)
        greedy=True (evaluation):
            - always pick the best known action
        """
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))  # explore
        return int(np.argmax(self.Q[state]))                  # exploit

    def update(self, state, action, reward, next_state, done):
        """
        The core Q-learning update rule:

        target    = reward + gamma × max(Q[next_state])   ← what we got + future value
        td_error  = target - Q[state][action]              ← how wrong were we?
        Q[s][a]  += alpha × td_error                      ← nudge Q toward truth

        If done=True (episode over), there is no future value so target = reward only.
        """
        current_q  = self.Q[state][action]
        future_q   = 0.0 if done else float(np.max(self.Q[next_state]))
        target     = reward + self.gamma * future_q
        td_error   = target - current_q
        self.Q[state][action] += self.alpha * td_error
        return abs(td_error)

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def record(self, total_reward, total_profit):
        """Save episode stats for plotting later."""
        self.rewards_history.append(total_reward)
        self.profits_history.append(total_profit)
        self.epsilon_history.append(self.epsilon)
        self.q_mean_history.append(float(np.mean(self.Q)))

    def best_action_for(self, state):
        """Return what the agent would do in this state (for inspection)."""
        return int(np.argmax(self.Q[state]))
