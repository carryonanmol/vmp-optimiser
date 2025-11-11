# rl_environment.py

import numpy as np
from simulator import PhysicalMachine, VirtualMachine # Make sure simulator.py is in the same folder

class VMPPlacementEnv:
    def __init__(self):
        self.pm_list = [
            PhysicalMachine(pm_id=1, cpu_capacity=32, ram_capacity=128),
            PhysicalMachine(pm_id=2, cpu_capacity=32, ram_capacity=128),
            PhysicalMachine(pm_id=3, cpu_capacity=48, ram_capacity=256),
            PhysicalMachine(pm_id=4, cpu_capacity=48, ram_capacity=256),
        ]
        self.action_space = len(self.pm_list)

    def get_state(self):
        state = []
        for pm in self.pm_list:
            cpu_percent = (pm.cpu_usage / pm.cpu_capacity) * 100 if pm.cpu_capacity > 0 else 0
            state.append(int(cpu_percent // 20)) # Discretize into 5 bins (0, 1, 2, 3, 4)
        return tuple(state)

    def step(self, action, vm_to_place):
        target_pm = self.pm_list[action]
        power_before = sum(200 for pm in self.pm_list if pm.is_active())

        if target_pm.place_vm(vm_to_place):
            power_after = sum(200 for pm in self.pm_list if pm.is_active())
            reward = power_before - power_after + 10 # Base reward + power saving bonus/penalty
            cpu_percent = (target_pm.cpu_usage / target_pm.cpu_capacity) * 100
            if cpu_percent > 80:
                reward -= 20 # Penalty for high utilization
            success = True
        else:
            reward = -50 # Large penalty for failure
            success = False

        new_state = self.get_state()
        # In simple RL, 'done' is usually True after one step if it's a single decision task
        done = True
        return new_state, reward, done, success # Returning success info can be useful

    def reset(self):
        self.pm_list = [
            PhysicalMachine(pm_id=1, cpu_capacity=32, ram_capacity=128),
            PhysicalMachine(pm_id=2, cpu_capacity=32, ram_capacity=128),
            PhysicalMachine(pm_id=3, cpu_capacity=48, ram_capacity=256),
            PhysicalMachine(pm_id=4, cpu_capacity=48, ram_capacity=256),
        ]
        return self.get_state()