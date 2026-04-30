from __future__ import annotations

from dataclasses import dataclass, field

from src.game.payoff import PayoffMatrix


@dataclass
class EpisodeHistory:
    round_index: int = 0
    previous_actions: dict[str, str | None] = field(default_factory=lambda: {"A": None, "B": None})
    cumulative_payoff: dict[str, float] = field(default_factory=lambda: {"A": 0.0, "B": 0.0})
    mutual_cooperation_count: int = 0
    mutual_defection_count: int = 0
    strategy_change_count: dict[str, int] = field(default_factory=lambda: {"A": 0, "B": 0})
    action_history: dict[str, list[str]] = field(default_factory=lambda: {"A": [], "B": []})

    def snapshot(self) -> dict[str, object]:
        return {
            "round_index": self.round_index,
            "previous_actions": dict(self.previous_actions),
            "cumulative_payoff": dict(self.cumulative_payoff),
            "mutual_cooperation_count": self.mutual_cooperation_count,
            "mutual_defection_count": self.mutual_defection_count,
            "strategy_change_count": dict(self.strategy_change_count),
        }


class IteratedPrisonersDilemma:
    def __init__(self, payoff_matrix: PayoffMatrix) -> None:
        self.payoff_matrix = payoff_matrix

    def play_round(self, action_a: str, action_b: str) -> tuple[int, int]:
        return self.payoff_matrix.resolve(action_a, action_b)

    def update_history(
        self,
        history: EpisodeHistory,
        action_a: str,
        action_b: str,
        payoff_a: float,
        payoff_b: float,
    ) -> None:
        if history.previous_actions["A"] is not None and history.previous_actions["A"] != action_a:
            history.strategy_change_count["A"] += 1
        if history.previous_actions["B"] is not None and history.previous_actions["B"] != action_b:
            history.strategy_change_count["B"] += 1

        history.previous_actions["A"] = action_a
        history.previous_actions["B"] = action_b
        history.cumulative_payoff["A"] += payoff_a
        history.cumulative_payoff["B"] += payoff_b
        history.action_history["A"].append(action_a)
        history.action_history["B"].append(action_b)
        history.round_index += 1

        if action_a == "C" and action_b == "C":
            history.mutual_cooperation_count += 1
        if action_a == "D" and action_b == "D":
            history.mutual_defection_count += 1
