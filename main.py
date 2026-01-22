import math
import random

e=1e-6
gamma = 0.95
actions=['U' , 'D' , 'R' , 'L']
terminal_states = [(0,0), (0,4)]

def get_indices(action , row , col):
    if action == 'U':
        new_row, new_col = row - 1, col  
    elif action == 'D':
        new_row, new_col = row + 1, col 
    elif action == 'R':
        new_row, new_col = row, col + 1  
    elif action == 'L':
        new_row, new_col = row, col - 1 
    
    if 0 <= new_row < 5 and 0 <= new_col < 5:
        return new_row, new_col
    return row, col  
def get_transitions(row , col , action):
    if action == 'L':
        dir=['L' , 'R' , 'U' , 'D']
    elif action =='R':
        dir =['R', 'L', 'U', 'D']
    elif action == 'U':
        dir=['U' , 'D', 'L', 'R']
    elif action =='D':
        dir=['D', 'U', 'R', 'L']
    
    prob=[0.7 , 0.1 , 0.1 , 0.1 ]
    transitions={}
    for (next_dir , next_prob) in zip(dir , prob):
        new_state= get_indices(next_dir , row , col)
        if new_state in transitions:
            transitions[new_state]+=next_prob 
        else:
         transitions[new_state]=next_prob
    return list(transitions.items())
    
def value_itration(r1, r2):
    # initial values = (rewards)
    V = [
        [r1, 1, 0, -1, r2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
    ]
    # rewards
    reward = [
        [r1, 1, 0, -1, r2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
    ]
    it = 0
    best_policy = [[0 for _ in range(5)] for _ in range(5)]

    while True:
        delta = 0
        V_new = [[0 for _ in range(5)] for _ in range(5)]
        for row in range(5):
            for col in range(5):
                if (row, col) in terminal_states:
                    V_new[row][col] = reward[row][col]
                    best_policy[row][col] = 'T'
                    continue
                max_action_value = -math.inf
                best_action = None
                for action in actions:
                    transitions = get_transitions(row, col, action)
                    sum_val = 0
                    for (new_row, new_col), prob in transitions:
                        sum_val += V[new_row][new_col] * prob
                    action_value_fn = reward[row][col] + sum_val * gamma
                    if action_value_fn > max_action_value:
                        best_action = action
                        max_action_value = action_value_fn

                V_new[row][col] = max_action_value
                best_policy[row][col] = best_action
                delta = max(delta, abs(V[row][col] - V_new[row][col]))
        V = V_new
        it += 1
        if delta <= e:
            print("Converged in", it)
            break
    return V, best_policy , it

def policy_iteration(r1, r2):
    reward = [
        [r1, 1, 0, -1, r2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2],
        [2, 1, 0, -1, -2]
    ]
    
    # Generate random policy
    it = 0
    policy = [[random.choice(actions) for _ in range(5)] for _ in range(5)]
    # Initial values = 0 
    V = [[0.0 for _ in range(5)] for _ in range(5)]
    
    while True:
        # Policy Evaluation 
        for r in range(5):
            for c in range(5):
                if (r, c) in terminal_states:
                    V[r][c] = reward[r][c]
                    policy[r][c] = 'T'
                    continue
                
                action = policy[r][c]
                total = 0
                for (new_row, new_col), prob in get_transitions(r, c, action):
                    total += prob * V[new_row][new_col]
                V[r][c] = reward[r][c] + gamma * total
        
        # Policy Improvement: Find best action for each state
        stable = True
        for r in range(5):
            for c in range(5):
                if (r, c) in terminal_states:
                    continue
                
                old_action = policy[r][c]
                best_action = None
                best_val = -math.inf
                
                # Find best action for this state
                for action in actions:
                    total = 0
                    for (new_row, new_col), prob in get_transitions(r, c, action):
                        total += prob * V[new_row][new_col]
                    val = reward[r][c] + gamma * total
                    if val > best_val:
                        best_val = val
                        best_action = action
                
                # Update policy
                policy[r][c] = best_action
                
                # Check if policy changed for this state
                if best_action != old_action:
                    stable = False
        
        it += 1
        
        # Convergence: if policy didn't change for ANY state, we're done
        if stable:
            print("Converged in", it)
            break
    
    return V, policy , it
    
cases = [
    (100, 110),
    (10, 100),
    (1, 10),
    (10, 15)
]
def explain_policy(r1, r2):
    if r2 > r1:
        return (
            "R2 is significantly larger than R1, so the agent prefers moving "
            "towards the right terminal even if it must pass through negative states. "
            "The discount factor encourages reaching the larger reward sooner."
        )
    elif r1 > r2:
        return (
            "R1 is larger, so the agent prefers staying on or returning to the left side. "
            "The policy avoids risky negative rewards on the right."
        )
    else:
        return (
            "R1 and R2 are comparable, so the agent balances between both rewards "
            "and prefers safer paths with consistent intermediate rewards."
        )
for r1, r2 in cases:
    print("\n" + "=" * 50)
    print(f"VALUE ITERATION — R1={r1}, R2={r2}")
    V, policy, it = value_itration(r1, r2)
    print(f"Converged in {it} iterations")

    print("\nPolicy:")
    for row in policy:
        print(row)

    print("\nValue Function:")
    for row in V:
        print([f"{v:.2f}" for v in row])

    print("\nExplanation:")
    print(explain_policy(r1, r2))

    print("\nPOLICY ITERATION ")
    V_pi, policy_pi , it  = policy_iteration(r1, r2)
    print(f"Converged in {it} iterations")
    print("Optimal Policy:")
    for row in policy_pi:
        print(row)
    print("\nValue Function:")
    for row in V_pi:
        print([f"{v:.2f}" for v in row])
