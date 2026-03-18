from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from gridworld import ACTION_PRIORITY, ACTIONS, GridWorldSpec, State


@dataclass
class ValueIterationResult:
    values: Dict[State, float]
    policy: Dict[State, str]
    optimal_action_sets: Dict[State, List[str]]
    iterations: int


@dataclass
class PolicyIterationResult:
    values: Dict[State, float]
    policy: Dict[State, str]
    optimal_action_sets: Dict[State, List[str]]
    policy_iterations: int
    evaluation_iterations_total: int


def _best_actions(action_values: Dict[str, float], tol: float = 1e-12) -> List[str]:
    best_val = max(action_values.values())
    tied = [a for a, v in action_values.items() if abs(v - best_val) <= tol]
    return sorted(tied, key=lambda a: ACTION_PRIORITY.index(a))


def _q_value(spec: GridWorldSpec, values: Dict[State, float], state: State, action: str, gamma: float) -> float:
    ns = spec.transitions[(state, action)]
    return spec.step_reward + gamma * values[ns]


def derive_greedy_policy(
    spec: GridWorldSpec,
    values: Dict[State, float],
    gamma: float,
) -> Tuple[Dict[State, str], Dict[State, List[str]]]:
    policy: Dict[State, str] = {}
    action_sets: Dict[State, List[str]] = {}
    for s in spec.nonterminal_states:
        q = {a: _q_value(spec, values, s, a, gamma) for a in ACTIONS}
        best = _best_actions(q)
        action_sets[s] = best
        policy[s] = best[0]
    return policy, action_sets


def value_iteration(
    spec: GridWorldSpec,
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_iterations: int = 100000,
) -> ValueIterationResult:
    values: Dict[State, float] = {s: 0.0 for s in spec.states}

    for iteration in range(1, max_iterations + 1):
        delta = 0.0
        new_values = dict(values)
        for s in spec.nonterminal_states:
            q_values = [_q_value(spec, values, s, a, gamma) for a in ACTIONS]
            updated = max(q_values)
            delta = max(delta, abs(updated - values[s]))
            new_values[s] = updated

        for ts in spec.terminal_states:
            new_values[ts] = 0.0

        values = new_values
        if delta < theta:
            policy, action_sets = derive_greedy_policy(spec, values, gamma)
            return ValueIterationResult(values, policy, action_sets, iteration)

    policy, action_sets = derive_greedy_policy(spec, values, gamma)
    return ValueIterationResult(values, policy, action_sets, max_iterations)


def evaluate_policy(
    spec: GridWorldSpec,
    policy_probs: Dict[State, Dict[str, float]],
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_iterations: int = 100000,
) -> Tuple[Dict[State, float], int]:
    values: Dict[State, float] = {s: 0.0 for s in spec.states}

    for iteration in range(1, max_iterations + 1):
        delta = 0.0
        new_values = dict(values)

        for s in spec.nonterminal_states:
            v = 0.0
            for a, p in policy_probs[s].items():
                ns = spec.transitions[(s, a)]
                v += p * (spec.step_reward + gamma * values[ns])
            delta = max(delta, abs(v - values[s]))
            new_values[s] = v

        for ts in spec.terminal_states:
            new_values[ts] = 0.0

        values = new_values
        if delta < theta:
            return values, iteration

    return values, max_iterations


def policy_iteration(
    spec: GridWorldSpec,
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_eval_iterations: int = 100000,
    max_policy_iterations: int = 1000,
) -> PolicyIterationResult:
    policy_probs: Dict[State, Dict[str, float]] = {
        s: {a: 0.25 for a in ACTIONS} for s in spec.nonterminal_states
    }

    total_eval_iterations = 0
    values: Dict[State, float] = {s: 0.0 for s in spec.states}

    for pol_iter in range(1, max_policy_iterations + 1):
        values, eval_iters = evaluate_policy(
            spec,
            policy_probs,
            gamma=gamma,
            theta=theta,
            max_iterations=max_eval_iterations,
        )
        total_eval_iterations += eval_iters

        stable = True
        for s in spec.nonterminal_states:
            q = {a: _q_value(spec, values, s, a, gamma) for a in ACTIONS}
            best = _best_actions(q)
            chosen = best[0]
            current = max(policy_probs[s], key=policy_probs[s].get)
            if current != chosen or abs(policy_probs[s][current] - 1.0) > 1e-12:
                stable = False

            policy_probs[s] = {a: 0.0 for a in ACTIONS}
            policy_probs[s][chosen] = 1.0

        if stable:
            policy, action_sets = derive_greedy_policy(spec, values, gamma)
            return PolicyIterationResult(
                values=values,
                policy=policy,
                optimal_action_sets=action_sets,
                policy_iterations=pol_iter,
                evaluation_iterations_total=total_eval_iterations,
            )

    policy, action_sets = derive_greedy_policy(spec, values, gamma)
    return PolicyIterationResult(
        values=values,
        policy=policy,
        optimal_action_sets=action_sets,
        policy_iterations=max_policy_iterations,
        evaluation_iterations_total=total_eval_iterations,
    )
