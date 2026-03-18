# RL Homework 1: 4x4+1 GridWorld

This workspace implements:
- Equiprobable random policy evaluation
- Value Iteration
- Policy Iteration

Environment specification:
- Two terminal goals at top-left and bottom-right corners
- Nonterminal states are labeled 1..15
- State 15 is below state 13
- At state 15: L -> 12, U -> 13, R -> 14, D -> 15
- Reward is -1 per step
- Discount gamma is 1
- Hitting a wall keeps the agent in the same state

Run with uv:

```powershell
uv sync
uv run python run_hw1.py
```

If you only want the virtual environment without installing the local project package:

```powershell
uv sync --no-install-project
```

## Results

Command used:

```powershell
uv run python run_hw1.py
```

### Equiprobable Random Policy Evaluation

- evaluation iterations: 426

```text
	goal  -14.000000  -20.000000  -22.000000
  -14.000000  -18.000000  -20.000000  -20.000000
  -20.000000  -20.000000  -18.000000  -14.000000
  -22.000000  -20.000000  -14.000000        goal
	      -20.000000
```

### Value Iteration

- iterations to converge: 4

```text
Optimal values:
	goal   -1.000000   -2.000000   -3.000000
   -1.000000   -2.000000   -3.000000   -2.000000
   -2.000000   -3.000000   -2.000000   -1.000000
   -3.000000   -2.000000   -1.000000        goal
	       -2.000000

Greedy policy (primary_action (all_tied_optimal_actions)):
	      goal             L (L)             L (L)           L (L/D)
	     U (U)           U (U/L)       U (U/L/R/D)             D (D)
	     U (U)       U (U/L/R/D)           R (R/D)             D (D)
	   U (U/R)             R (R)             R (R)              goal
			       R (R)
```

### Policy Iteration

- policy improvement rounds: 3
- total evaluation iterations: 434

```text
Optimal values:
	goal   -1.000000   -2.000000   -3.000000
   -1.000000   -2.000000   -3.000000   -2.000000
   -2.000000   -3.000000   -2.000000   -1.000000
   -3.000000   -2.000000   -1.000000        goal
	       -2.000000

Greedy policy (primary_action (all_tied_optimal_actions)):
	      goal             L (L)             L (L)           L (L/D)
	     U (U)           U (U/L)       U (U/L/R/D)             D (D)
	     U (U)       U (U/L/R/D)           R (R/D)             D (D)
	   U (U/R)             R (R)             R (R)              goal
			       R (R)
```

### Consistency Check

```text
max |V*_VI - V*_PI| = 0.000000000000
```
