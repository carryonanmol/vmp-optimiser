# optimizer.py (Final Version: Q-Learning Focus + All Stats + All 4 Graphs)

import random
import joblib
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import pandas as pd

# We reuse the classes from our simulator
from simulator import PhysicalMachine, VirtualMachine

# --- Load the Trained RL Model (The "Brain") ---
try:
    Q_TABLE = joblib.load('q_table.pkl')
    print("✅ Q-learning model 'q_table.pkl' loaded successfully.")
except FileNotFoundError:
    print("❌ Error: 'q_table.pkl' not found. Please run train_rl_agent.py first.")
    Q_TABLE = None

# --- Placement Algorithms ---

def q_learning_placement(vm_to_place, physical_machines):
    """This is our intelligent ML model making a decision."""
    state = []
    for pm in physical_machines:
        cpu_percent = (pm.cpu_usage / pm.cpu_capacity) * 100 if pm.cpu_capacity > 0 else 0
        state.append(int(cpu_percent // 20))
    state = tuple(state)

    if state in Q_TABLE:
        action = np.argmax(Q_TABLE[state])
    else:
        for i, pm in enumerate(physical_machines):
            if pm.can_host(vm_to_place):
                action = i
                break
        else:
            return False

    if physical_machines[action].place_vm(vm_to_place):
        return True
    else:
        for pm in physical_machines:
            if pm.place_vm(vm_to_place):
                return True
        return False

def first_fit_placement(vm_to_place, physical_machines):
    """Baseline Algorithm 1."""
    for pm in physical_machines:
        if pm.place_vm(vm_to_place):
            return True
    return False

def best_fit_placement(vm_to_place, physical_machines):
    """Baseline Algorithm 2."""
    best_pm = None
    min_remaining_cpu = float('inf')
    for pm in physical_machines:
        if pm.can_host(vm_to_place):
            remaining_cpu = pm.cpu_capacity - (pm.cpu_usage + vm_to_place.cpu_request)
            if remaining_cpu < min_remaining_cpu:
                min_remaining_cpu = remaining_cpu
                best_pm = pm
    if best_pm:
        best_pm.place_vm(vm_to_place)
        return True
    return False

def worst_fit_placement(vm_to_place, physical_machines):
    """Baseline Algorithm 3."""
    best_pm = None
    max_remaining_cpu = -1
    for pm in physical_machines:
        if pm.can_host(vm_to_place):
            remaining_cpu = pm.cpu_capacity - (pm.cpu_usage + vm_to_place.cpu_request)
            if remaining_cpu > max_remaining_cpu:
                max_remaining_cpu = remaining_cpu
                best_pm = pm
    if best_pm:
        best_pm.place_vm(vm_to_place)
        return True
    return False

# --- Main Simulation Runner ---
def run_simulation(placement_policy, master_seed):
    pm_list = [
        PhysicalMachine(pm_id=1, cpu_capacity=32, ram_capacity=128),
        PhysicalMachine(pm_id=2, cpu_capacity=32, ram_capacity=128),
        PhysicalMachine(pm_id=3, cpu_capacity=48, ram_capacity=256),
        PhysicalMachine(pm_id=4, cpu_capacity=48, ram_capacity=256),
    ]
    total_energy_consumed_Wh = 0
    total_vms_placed = 0

    for step in range(1, 51):
        random.seed(master_seed * 1000 + step)
        new_vm = VirtualMachine(vm_id=step + 100, cpu_request=random.choice([2, 4, 8, 12]), ram_request=random.choice([8, 16, 32, 64]))
        if placement_policy(new_vm, pm_list):
            total_vms_placed += 1
        active_pms = sum(1 for pm in pm_list if pm.is_active())
        total_energy_consumed_Wh += active_pms * 200

    return total_energy_consumed_Wh, total_vms_placed

# --- Graphing Functions ---

def create_overview_graph(results, num_runs):
    """Generates the main comparison bar chart for all metrics."""
    labels = list(results.keys())
    energy_means = [res['energy_mean'] for res in results.values()]
    placed_means = [res['placed_mean'] for res in results.values()]
    failed_means = [res['failed_mean'] for res in results.values()]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 7))
    rects1 = ax.bar(x - width, energy_means, width, label='Energy (kWh)', color='skyblue')
    rects2 = ax.bar(x, placed_means, width, label='VMs Placed', color='lightgreen')
    rects3 = ax.bar(x + width, failed_means, width, label='VMs Failed', color='salmon')

    ax.set_ylabel('Average Scores')
    ax.set_title(f'Overall Performance Comparison (Average of {num_runs} Runs)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.bar_label(rects1, padding=3, fmt='%.2f')
    ax.bar_label(rects2, padding=3, fmt='%.1f')
    ax.bar_label(rects3, padding=3, fmt='%.1f')

    fig.tight_layout()
    plt.savefig('comparison_overview_chart.png')
    plt.show()

def create_energy_boxplot(all_run_data, num_runs):
    """Generates a box plot showing the distribution of energy consumption."""
    labels = list(all_run_data.keys())
    energy_data = [all_run_data[label]['energy'] for label in labels]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(energy_data, labels=labels, patch_artist=True, showmeans=True)

    ax.set_ylabel('Energy Consumption (kWh)')
    ax.set_title(f'Distribution of Energy Consumption ({num_runs} Runs)')
    ax.yaxis.grid(True)

    plt.savefig('energy_distribution_boxplot.png')
    plt.show()

def create_placement_barchart(results, num_runs):
    """Generates a bar chart focusing on VMs Placed."""
    labels = list(results.keys())
    placed_means = [res['placed_mean'] for res in results.values()]

    x = np.arange(len(labels))
    width = 0.6

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(x, placed_means, width, color='lightgreen')

    ax.set_ylabel('Average Number of VMs Placed')
    ax.set_title(f'VM Placement Success Comparison (Average of {num_runs} Runs)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.bar_label(bars, fmt='%.1f', padding=3)

    fig.tight_layout()
    plt.savefig('vm_placement_barchart.png')
    plt.show()

def create_tradeoff_scatterplot(results, num_runs):
    """Generates a scatter plot showing Energy vs. VMs Placed."""
    labels = list(results.keys())
    energy_means = [res['energy_mean'] for res in results.values()]
    placed_means = [res['placed_mean'] for res in results.values()]

    fig, ax = plt.subplots(figsize=(8, 8))
    # Use specific colors for clarity
    colors = ['red', 'blue', 'green', 'orange']
    
    ax.scatter(placed_means, energy_means, c=colors[:len(labels)], s=150, alpha=0.8)

    for i, label in enumerate(labels):
        ax.annotate(label, (placed_means[i] + 0.1, energy_means[i] + 0.1))

    ax.set_xlabel('Average VMs Placed')
    ax.set_ylabel('Average Energy Consumption (kWh)')
    ax.set_title(f'Energy vs. Placement Trade-off (Average of {num_runs} Runs)')
    ax.grid(True)
    ax.invert_yaxis() # Lower energy is better

    plt.savefig('energy_vs_placement_tradeoff.png')
    plt.show()


# --- Main Execution Block ---
if __name__ == "__main__":
    if Q_TABLE is None:
        print("Halting execution because the Q-learning model file is missing.")
    else:
        NUM_RUNS = 30 # Use 30 for robust results, 10 for faster testing
        
        # Store data for all runs for statistical analysis
        individual_run_data = {
            "Q-Learning Agent": {'energy': [], 'placed': []},
            "First-Fit": {'energy': [], 'placed': []},
            "Best-Fit": {'energy': [], 'placed': []},
            "Worst-Fit": {'energy': [], 'placed': []},
        }

        # Store data in a flat list for ANOVA/Tukey
        all_results_data = [] # For energy values
        group_labels = []     # For algorithm names

        print(f"--- Running {NUM_RUNS} full simulation runs for comparison ---")
        for i in range(NUM_RUNS):
            print(f"Starting Run {i+1}/{NUM_RUNS}...")

            policies = {
                "Q-Learning Agent": q_learning_placement,
                "First-Fit": first_fit_placement,
                "Best-Fit": best_fit_placement,
                "Worst-Fit": worst_fit_placement,
            }

            for name, policy_func in policies.items():
                energy, placed = run_simulation(policy_func, master_seed=i)
                
                # Store for stats
                individual_run_data[name]['energy'].append(energy / 1000)
                individual_run_data[name]['placed'].append(placed)

                # Store for ANOVA
                all_results_data.append(energy / 1000)
                group_labels.append(name)

        # --- Calculate Mean Results for Graphs ---
        final_graph_results = {
            name: {
                "energy_mean": np.mean(data['energy']),
                "placed_mean": np.mean(data['placed']),
                "failed_mean": 50 - np.mean(data['placed']) # Total VMs (50) - VMs placed
            } for name, data in individual_run_data.items()
        }

        # --- Generate All Graphs ---
        print("\nGenerating Graphs...")
        create_overview_graph(final_graph_results, NUM_RUNS)
        create_energy_boxplot(individual_run_data, NUM_RUNS)
        create_placement_barchart(final_graph_results, NUM_RUNS)
        create_tradeoff_scatterplot(final_graph_results, NUM_RUNS)

        # --- Perform and Print Statistical Analysis ---
        print("\n\n" + "="*50)
        print("            STATISTICAL ANALYSIS (ANOVA)            ")
        print("="*50)

        f_statistic, p_value = stats.f_oneway(
            individual_run_data["Q-Learning Agent"]['energy'],
            individual_run_data["First-Fit"]['energy'], 
            individual_run_data["Best-Fit"]['energy'], 
            individual_run_data["Worst-Fit"]['energy']
        )

        print(f"ANOVA Test for Energy Consumption:")
        print(f"  F-statistic: {f_statistic:.4f}")
        print(f"  p-value: {p_value:.4f}")
        alpha = 0.05
        if p_value < alpha:
            print("\nConclusion: The p-value is less than 0.05. This indicates a statistically significant")
            print("difference in mean energy consumption among the placement algorithms.")
        else:
            print("\nConclusion: The p-value is greater than 0.05. We cannot conclude that there is a")
            print("statistically significant difference in mean energy consumption.")
        print("="*50)

        print("\n\n" + "="*50)
        print("      POST-HOC ANALYSIS (TUKEY'S HSD TEST)      ")
        print("="*50)
        tukey_results = pairwise_tukeyhsd(endog=all_results_data, groups=group_labels, alpha=0.05)
        print(tukey_results)
        print("="*50)
        
        print("\n--- Project Execution Complete ---")