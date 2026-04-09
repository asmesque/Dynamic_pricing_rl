
import numpy as np

def run_episode(env, agent, train=True):
    """
    Run one full episode (50 steps by default).
    
    train=True  → agent explores and updates Q-table
    train=False → agent uses best known actions only (evaluation)
    """
    state        = env.reset()
    total_reward = 0.0
    total_profit = 0.0
    prices       = []

    while True:
        action                         = agent.select_action(state, greedy=not train)
        next_state, reward, done, info = env.step(action)

        if train:
            agent.update(state, action, reward, next_state, done)

        total_reward += reward
        total_profit += info['profit']
        prices.append(info['price'])
        state = next_state

        if done:
            break

    return {
        'total_reward'   : total_reward,
        'total_profit'   : total_profit,
        'avg_price'      : np.mean(prices),
        'price_volatility': np.std(prices),
        'n_steps'        : env.step_idx,
    }


def train(env, agent, n_episodes=1000, eval_every=50, verbose=True):
    """
    Full training loop.

    Every `eval_every` episodes we pause training and test the
    greedy policy (no exploration) to see true performance.
    """
    history = {
        'train_rewards' : [],
        'train_profits' : [],
        'eval_rewards'  : [],
        'eval_profits'  : [],
        'eval_episodes' : [],
        'epsilon'       : [],
        'q_mean'        : [],
    }

    print(f"Training for {n_episodes} episodes...\n")

    for ep in range(1, n_episodes + 1):

        # ── Training step ──────────────────────────────────────────
        stats = run_episode(env, agent, train=True)
        agent.decay_epsilon()
        agent.record(stats['total_reward'], stats['total_profit'])

        history['train_rewards'].append(stats['total_reward'])
        history['train_profits'].append(stats['total_profit'])
        history['epsilon'].append(agent.epsilon)
        history['q_mean'].append(float(np.mean(agent.Q)))

        # ── Periodic evaluation ────────────────────────────────────
        if ep % eval_every == 0:
            eval_stats = run_episode(env, agent, train=False)
            history['eval_rewards'].append(eval_stats['total_reward'])
            history['eval_profits'].append(eval_stats['total_profit'])
            history['eval_episodes'].append(ep)

            if verbose:
                print(f"  Episode {ep:5d}/{n_episodes} | "
                      f"Train Profit: {stats['total_profit']:8.2f} | "
                      f"Eval Profit: {eval_stats['total_profit']:8.2f} | "
                      f"ε={agent.epsilon:.3f} | "
                      f"Q̄={history['q_mean'][-1]:.3f}")

    print("\n✅ Training complete!")
    return history
