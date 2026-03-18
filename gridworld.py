from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

Action = str
State = str

ACTIONS: List[Action] = ["U", "D", "L", "R"]
ACTION_PRIORITY: List[Action] = ["U", "L", "R", "D"]


@dataclass(frozen=True)
class GridWorldSpec:
    states: List[State]
    nonterminal_states: List[State]
    terminal_states: List[State]
    transitions: Dict[Tuple[State, Action], State]
    step_reward: float = -1.0


class ExtendedGridWorld:
    """4x4 gridworld with two corner goals and an extra state 15 below 13.

    Layout:
        goal, 1,  2,  3
        4,    5,  6,  7
        8,    9, 10, 11
        12,  13, 14, goal
              15
    """

    TOP_LEFT_GOAL = "goal_tl"
    BOTTOM_RIGHT_GOAL = "goal_br"

    def __init__(self) -> None:
        self._coord_to_state: Dict[Tuple[int, int], State] = {
            (0, 0): self.TOP_LEFT_GOAL,
            (0, 1): "1",
            (0, 2): "2",
            (0, 3): "3",
            (1, 0): "4",
            (1, 1): "5",
            (1, 2): "6",
            (1, 3): "7",
            (2, 0): "8",
            (2, 1): "9",
            (2, 2): "10",
            (2, 3): "11",
            (3, 0): "12",
            (3, 1): "13",
            (3, 2): "14",
            (3, 3): self.BOTTOM_RIGHT_GOAL,
            (4, 1): "15",
        }
        self._state_to_coord: Dict[State, Tuple[int, int]] = {
            state: coord for coord, state in self._coord_to_state.items()
        }
        self._terminal_states = [self.TOP_LEFT_GOAL, self.BOTTOM_RIGHT_GOAL]
        self._states = [
            self.TOP_LEFT_GOAL,
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12",
            "13",
            "14",
            self.BOTTOM_RIGHT_GOAL,
            "15",
        ]

    def spec(self) -> GridWorldSpec:
        transitions: Dict[Tuple[State, Action], State] = {}
        for s in self._states:
            if s in self._terminal_states:
                continue
            for a in ACTIONS:
                transitions[(s, a)] = self.next_state(s, a)

        nonterminal = [s for s in self._states if s not in self._terminal_states]
        return GridWorldSpec(
            states=list(self._states),
            nonterminal_states=nonterminal,
            terminal_states=list(self._terminal_states),
            transitions=transitions,
            step_reward=-1.0,
        )

    def next_state(self, state: State, action: Action) -> State:
        if state in self._terminal_states:
            return state

        if state == "15":
            if action == "L":
                return "12"
            if action == "U":
                return "13"
            if action == "R":
                return "14"
            if action == "D":
                return "15"

        row, col = self._state_to_coord[state]
        move = {
            "U": (-1, 0),
            "D": (1, 0),
            "L": (0, -1),
            "R": (0, 1),
        }[action]
        nxt = (row + move[0], col + move[1])
        return self._coord_to_state.get(nxt, state)

    @staticmethod
    def display_label(state: State) -> str:
        if state in {ExtendedGridWorld.TOP_LEFT_GOAL, ExtendedGridWorld.BOTTOM_RIGHT_GOAL}:
            return "goal"
        return state
