# Gridworld Value & Policy Iteration

This project implements **Value Iteration** and **Policy Iteration** algorithms to solve a **stochastic Gridworld Markov Decision Process (MDP)** using Python.

The environment is a 5×5 grid where an agent moves probabilistically and aims to maximize cumulative rewards while avoiding negative states.

---

##  Concepts Covered
- Reinforcement Learning (Dynamic Programming)
- Markov Decision Processes (MDP)
- Value Iteration
- Policy Iteration
- Stochastic Transitions
- Optimal Policy Extraction

---

## Environment Description
- Grid size: **5 × 5**
- Actions: **Up, Down, Left, Right**
- Actions are **stochastic**:
  - Intended direction: 70%
  - Other directions: 10% each
- Terminal states:
  - (0,0)
  - (0,4)
- Discount factor (γ): **0.95**

---

## Algorithms Implemented

### Value Iteration
- Iteratively updates the value function
- Extracts the optimal policy after convergence
- Stops when value changes are below a small threshold (ε)

### Policy Iteration
- Starts with a random policy
- Alternates between:
  - Policy evaluation
  - Policy improvement
- Stops when the policy becomes stable

---

## Experiments
The algorithms are tested under different reward settings for terminal states:
- (R1, R2) = (100, 110)
- (10, 100)
- (1, 10)
- (10, 15)

This helps analyze how reward values affect:
- Optimal policy direction
- Risk-taking behavior
- Convergence speed

---

## Output
For each experiment, the program prints:
- Number of iterations to convergence
- Optimal policy grid
- Value function grid
- Explanation of policy behavior

---


