
import numpy as np
import pandas as pd

class RetailPricingEnv:

    def __init__(self, df, episode_length=50, seed=42):
        if isinstance(df, str):
            df = pd.read_csv(df)
        self.df = df.reset_index(drop=True)
        self.episode_length = episode_length
        self.rng = np.random.default_rng(seed)

        self.action_deltas = np.array([-0.15, -0.05, 0.0, 0.05, 0.15])
        self.n_actions = len(self.action_deltas)

        self.n_comp_bins   = 5
        self.n_demand_bins = 5
        self.n_seasons     = 4
        self.n_inv_bins    = 4

        self._fit_bins()

        self.step_idx      = 0
        self.current_row   = 0
        self.current_price = 0.0
        self.inventory     = 0.0

    def _fit_bins(self):
        comp_ratio = self.df['unit_price'] / (self.df['comp_1'] + 1e-9)
        self.comp_bins   = np.percentile(comp_ratio, np.linspace(0, 100, self.n_comp_bins + 1))
        self.demand_bins = np.percentile(self.df['demand_score'], np.linspace(0, 100, self.n_demand_bins + 1))
        self.inv_bins    = np.percentile(self.df['stock_level'], np.linspace(0, 100, self.n_inv_bins + 1))

    def _to_bin(self, value, edges, n_bins):
        return int(np.clip(np.digitize(value, edges[1:-1]), 0, n_bins - 1))

    def _get_season(self, month):
        return (int(month) - 1) // 3

    def _get_state(self, row, price):
        comp_ratio = price / (row['comp_1'] + 1e-9)
        s0 = self._to_bin(comp_ratio,          self.comp_bins,   self.n_comp_bins)
        s1 = self._to_bin(row['demand_score'],  self.demand_bins, self.n_demand_bins)
        s2 = self._get_season(row['month'])
        s3 = self._to_bin(row['stock_level'],   self.inv_bins,    self.n_inv_bins)
        return (s0, s1, s2, s3)

    def _simulate_demand(self, row, price):
        base_qty   = max(row['qty'], 1.0)
        comp_price = max(row['comp_1'], 0.01)
        elasticity = 1.0 + row['demand_score'] * 0.5
        qty = base_qty * (comp_price / price) ** elasticity
        return max(qty, 0.0)

    def _compute_reward(self, row, price, qty_sold):
        profit           = (price - row['unit_cost']) * qty_sold
        holding_penalty  = max(0.0, self.inventory - qty_sold) * 0.01
        stockout_penalty = max(0.0, qty_sold - self.inventory) * 0.05
        return float(profit - holding_penalty - stockout_penalty)

    def reset(self):
        self.step_idx      = 0
        self.current_row   = int(self.rng.integers(0, len(self.df)))
        row                = self.df.iloc[self.current_row]
        self.current_price = float(row['unit_price'])
        self.inventory     = float(row['stock_level'])
        return self._get_state(row, self.current_price)

    def step(self, action):
        row       = self.df.iloc[self.current_row]
        delta     = self.action_deltas[action]
        new_price = self.current_price * (1 + delta)
        new_price = float(np.clip(new_price, row['unit_cost'] * 1.01, row['comp_1'] * 3.0))

        qty_sold       = self._simulate_demand(row, new_price)
        qty_sold       = min(qty_sold, self.inventory)
        self.inventory = max(0.0, self.inventory - qty_sold)

        reward = self._compute_reward(row, new_price, qty_sold)

        self.current_price = new_price
        self.current_row   = (self.current_row + 1) % len(self.df)
        self.step_idx     += 1

        next_row   = self.df.iloc[self.current_row]
        next_state = self._get_state(next_row, self.current_price)

        done = (self.step_idx >= self.episode_length) or (self.inventory < 1.0)

        info = {
            'price'    : new_price,
            'qty_sold' : qty_sold,
            'profit'   : (new_price - row['unit_cost']) * qty_sold,
            'inventory': self.inventory,
        }
        return next_state, reward, done, info

    @property
    def state_shape(self):
        return (self.n_comp_bins, self.n_demand_bins,
                self.n_seasons, self.n_inv_bins, self.n_actions)
