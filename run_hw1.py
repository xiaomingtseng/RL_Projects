from __future__ import annotations

from typing import Dict, List

from dp_algorithms import evaluate_policy, policy_iteration, value_iteration
from gridworld import ACTIONS, ExtendedGridWorld


def _format_value_grid(values: Dict[str, float]) -> str:
    rows: List[List[str]] = [
        ["goal_tl", "1", "2", "3"],
        ["4", "5", "6", "7"],
        ["8", "9", "10", "11"],
        ["12", "13", "14", "goal_br"],
        ["", "15", "", ""],
    ]
    lines: List[str] = []
    for row in rows:
        cells: List[str] = []
        for s in row:
            if s == "":
                cells.append(" " * 12)
            elif s in {"goal_tl", "goal_br"}:
                cells.append(f"{'goal':>12}")
            else:
                cells.append(f"{values[s]:>12.6f}")
        lines.append("".join(cells))
    return "\n".join(lines)


def _format_policy_grid(policy: Dict[str, str], action_sets: Dict[str, List[str]]) -> str:
    rows: List[List[str]] = [
        ["goal_tl", "1", "2", "3"],
        ["4", "5", "6", "7"],
        ["8", "9", "10", "11"],
        ["12", "13", "14", "goal_br"],
        ["", "15", "", ""],
    ]
    lines: List[str] = []
    for row in rows:
        cells: List[str] = []
        for s in row:
            if s == "":
                cells.append(" " * 18)
            elif s in {"goal_tl", "goal_br"}:
                cells.append(f"{'goal':>18}")
            else:
                best = "/".join(action_sets[s])
                primary = policy[s]
                cells.append(f"{primary} ({best})".rjust(18))
        lines.append("".join(cells))
    return "\n".join(lines)


def main() -> None:
    env = ExtendedGridWorld()
    spec = env.spec()

    gamma = 1.0
    theta = 1e-10

    random_policy = {s: {a: 0.25 for a in ACTIONS} for s in spec.nonterminal_states}
    random_values, random_eval_iters = evaluate_policy(spec, random_policy, gamma=gamma, theta=theta)

    vi_result = value_iteration(spec, gamma=gamma, theta=theta)
    pi_result = policy_iteration(spec, gamma=gamma, theta=theta)

    max_diff = max(abs(vi_result.values[s] - pi_result.values[s]) for s in spec.states)

    print("=== Problem Setup ===")
    print("step_reward = -1, gamma = 1, wall => stay, terminal = two corner goals")
    print("extra state 15 is below 13; at 15: L->12, U->13, R->14, D->15")

    print("\n=== Equiprobable Random Policy Evaluation ===")
    print(f"evaluation iterations: {random_eval_iters}")
    print(_format_value_grid(random_values))

    print("\n=== Value Iteration ===")
    print(f"iterations to converge: {vi_result.iterations}")
    print("Optimal values:")
    print(_format_value_grid(vi_result.values))
    print("Greedy policy (primary_action (all_tied_optimal_actions)):")
    print(_format_policy_grid(vi_result.policy, vi_result.optimal_action_sets))

    print("\n=== Policy Iteration ===")
    print(f"policy improvement rounds: {pi_result.policy_iterations}")
    print(f"total evaluation iterations: {pi_result.evaluation_iterations_total}")
    print("Optimal values:")
    print(_format_value_grid(pi_result.values))
    print("Greedy policy (primary_action (all_tied_optimal_actions)):")
    print(_format_policy_grid(pi_result.policy, pi_result.optimal_action_sets))

    print("\n=== Consistency Check ===")
    print(f"max |V*_VI - V*_PI| = {max_diff:.12f}")


if __name__ == "__main__":
    main()
