# train_rl_agent.py

import numpy as np
import random
import joblib
from rl_environment import VMPPlacementEnv
from simulator import VirtualMachine

# --- Q-Learning Hyperparameters ---
alpha = 0.1  # Learning rate
gamma = 0.6  # Discount factor
epsilon = 0.1 # Exploration rate
num_episodes = 10000

# --- Training the Agent ---
def train_agent():
    env = VMPPlacementEnv()
    
    # Initialize the Q-table with zeros.
    # The state space is large, so we'll use a dictionary.
    q_table = {}

    print(f"--- Starting Q-learning Training for {num_episodes} episodes ---")

    for i in range(num_episodes):
        state = env.reset()
        done = False
        
        # In each episode, we try to place 50 VMs
        for _ in range(50):
            # Create a new random VM
            vm = VirtualMachine(vm_id=1, cpu_request=random.choice([2, 4, 8]), ram_request=random.choice([8, 16, 32]))
            
            # Ensure the state exists in the Q-table
            if state not in q_table:
                q_table[state] = np.zeros(env.action_space)

            # Epsilon-greedy strategy: Explore or Exploit
            if random.uniform(0, 1) < epsilon:
                action = random.randint(0, env.action_space - 1) # Explore
            else:
                action = np.argmax(q_table[state]) # Exploit

            # Take the action
            next_state, reward, done, success = env.step(action, vm)
            
            # Ensure the next_state exists in the Q-table
            if next_state not in q_table:
                q_table[next_state] = np.zeros(env.action_space)

            # Q-learning formula
            old_value = q_table[state][action]
            next_max = np.max(q_table[next_state])
            new_value = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
            q_table[state][action] = new_value
            
            state = next_state
        
        if (i + 1) % 1000 == 0:
            print(f"Episode {i+1}/{num_episodes} complete.")

    print("\n--- Training finished ---")
    
    # Save the trained Q-table
    joblib.dump(q_table, 'q_table.pkl')
    print("✅ Q-table saved to 'q_table.pkl'")

if __name__ == "__main__":
    train_agent()