
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def smooth(values, window=20):
    """Rolling average to smooth noisy training curves."""
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid')

def plot_training_overview(history):
    """4-panel overview of the entire training process."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle('Q-Learning Agent — Training Overview', fontsize=15, fontweight='bold')

    episodes = np.arange(1, len(history['train_profits']) + 1)

    # ── Panel 1: Training Profit ──────────────────────────────────
    ax = axes[0, 0]
    ax.plot(episodes, history['train_profits'], alpha=0.25, color='steelblue', linewidth=0.8)
    sw = smooth(history['train_profits'], window=30)
    ax.plot(np.arange(30, len(history['train_profits']) + 1), sw,
            color='steelblue', linewidth=2, label='Smoothed (window=30)')
    ax.set_title('Training Profit per Episode')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Profit')
    ax.legend()

    # ── Panel 2: Eval Profit ──────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(history['eval_episodes'], history['eval_profits'],
            color='green', linewidth=2, marker='o', markersize=4)
    ax.set_title('Evaluation Profit (Greedy Policy, every 50 eps)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Profit')
    ax.axhline(y=np.mean(history['eval_profits']), color='red',
               linestyle='--', alpha=0.6, label=f"Mean: {np.mean(history['eval_profits']):.0f}")
    ax.legend()

    # ── Panel 3: Epsilon Decay ────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(episodes, history['epsilon'], color='orange', linewidth=2)
    ax.fill_between(episodes, history['epsilon'], alpha=0.15, color='orange')
    ax.set_title('Exploration Rate (ε) Decay')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Epsilon')
    ax.set_ylim(0, 1.05)
    ax.annotate('Mostly\nExploring', xy=(100, 0.85), fontsize=9, color='orange')
    ax.annotate('Mostly\nExploiting', xy=(800, 0.1), fontsize=9, color='green')

    # ── Panel 4: Q-value Convergence ─────────────────────────────
    ax = axes[1, 1]
    ax.plot(episodes, history['q_mean'], color='purple', linewidth=2)
    ax.fill_between(episodes, history['q_mean'], alpha=0.1, color='purple')
    ax.set_title('Mean Q-Value Convergence')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Mean Q(s,a)')

    plt.tight_layout()
    plt.savefig('plots/01_training_overview.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved → plots/01_training_overview.png")


def plot_baseline_comparison(q_profits, baseline_results):
    """Bar chart comparing Q-agent vs all baselines."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Q-Learning vs Baseline Agents — Profit Comparison',
                 fontsize=13, fontweight='bold')

    agents  = ['Q-Learning\n(Ours)'] + list(baseline_results.keys())
    means   = [np.mean(q_profits)] + [np.mean(v) for v in baseline_results.values()]
    stds    = [np.std(q_profits)]  + [np.std(v)  for v in baseline_results.values()]
    colors  = ['green', 'steelblue', 'coral', 'orange', 'purple']

    # Bar chart
    ax = axes[0]
    bars = ax.bar(agents, means, yerr=stds, color=colors,
                  capsize=5, edgecolor='black', linewidth=0.8)
    ax.set_title('Mean Profit per Episode')
    ax.set_ylabel('Mean Profit')
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stds)*0.02,
                f'{mean:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Box plot
    ax = axes[1]
    all_data   = [q_profits] + list(baseline_results.values())
    bp = ax.boxplot(all_data, patch_artist=True, notch=False)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(agents, fontsize=8)
    ax.set_title('Profit Distribution per Agent')
    ax.set_ylabel('Profit per Episode')

    plt.tight_layout()
    plt.savefig('plots/02_baseline_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved → plots/02_baseline_comparison.png")


def plot_policy_heatmap(agent, env):
    """
    Show what price action the agent takes in each state.
    We fix season=1 (Q2) and inventory=1 (medium stock)
    and vary competitor_bin vs demand_bin.
    """
    action_names = ['-15%', '-5%', 'hold', '+5%', '+15%']
    season, inv_bin = 1, 1

    grid = np.zeros((env.n_comp_bins, env.n_demand_bins))
    for c in range(env.n_comp_bins):
        for d in range(env.n_demand_bins):
            state = (c, d, season, inv_bin)
            grid[c, d] = agent.best_action_for(state)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, cmap='RdYlGn', vmin=0, vmax=4, aspect='auto')

    cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(action_names)
    cbar.set_label('Price Action', fontsize=11)

    ax.set_xticks(range(env.n_demand_bins))
    ax.set_xticklabels([f'D{i}' for i in range(env.n_demand_bins)])
    ax.set_yticks(range(env.n_comp_bins))
    ax.set_yticklabels([f'C{i}\n({"cheap" if i<=1 else "parity" if i==2 else "expensive"})' 
                        for i in range(env.n_comp_bins)])
    ax.set_xlabel('Demand Level (D0=low → D4=high)', fontsize=11)
    ax.set_ylabel('Our Price vs Competitor (C0=cheapest)', fontsize=11)
    ax.set_title('Learned Pricing Policy Heatmap\n(Season=Q2, Inventory=Medium)',
                 fontsize=12, fontweight='bold')

    # Annotate each cell
    for c in range(env.n_comp_bins):
        for d in range(env.n_demand_bins):
            ax.text(d, c, action_names[int(grid[c, d])],
                    ha='center', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('plots/03_policy_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved → plots/03_policy_heatmap.png")


def plot_metrics_summary(q_profits, baseline_results):
    """Final summary table as a visual."""
    agents  = ['Q-Learning'] + list(baseline_results.keys())
    means   = [np.mean(q_profits)] + [np.mean(v) for v in baseline_results.values()]
    stds    = [np.std(q_profits)]  + [np.std(v)  for v in baseline_results.values()]
    best    = max(means)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')

    table_data = []
    for name, mean, std in zip(agents, means, stds):
        improvement = ((mean - means[-1]) / abs(means[-1]) * 100) if means[-1] != 0 else 0
        table_data.append([name, f'{mean:.1f}', f'{std:.1f}',
                           f'{improvement:+.1f}%' if name != 'Rule-Based' else 'baseline'])

    table = ax.table(
        cellText=table_data,
        colLabels=['Agent', 'Mean Profit', 'Std Dev', 'vs Rule-Based'],
        cellLoc='center', loc='center',
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    # Highlight Q-Learning row in green
    for col in range(4):
        table[(1, col)].set_facecolor('#c8f7c5')
        table[(1, col)].set_text_props(fontweight='bold')

    ax.set_title('Performance Summary — All Agents', fontsize=13,
                 fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('plots/04_metrics_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved → plots/04_metrics_summary.png")
