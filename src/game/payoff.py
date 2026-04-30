from __future__ import annotations

from dataclasses import dataclass


COOPERATE = "C"
DEFECT = "D"


@dataclass(frozen=True)
class PayoffMatrix:
    temptation: int = 5
    reward: int = 3
    punishment: int = 1
    sucker: int = 0

    @classmethod
    def from_config(cls, config: dict[str, int]) -> "PayoffMatrix":
        return cls(
            temptation=int(config["T"]),
            reward=int(config["R"]),
            punishment=int(config["P"]),
            sucker=int(config["S"]),
        )

    def resolve(self, action_a: str, action_b: str) -> tuple[int, int]:
        if action_a == COOPERATE and action_b == COOPERATE:
            return self.reward, self.reward
        if action_a == COOPERATE and action_b == DEFECT:
            return self.sucker, self.temptation
        if action_a == DEFECT and action_b == COOPERATE:
            return self.temptation, self.sucker
        return self.punishment, self.punishment


def action_to_numeric(action: str | None) -> int:
    if action == COOPERATE:
        return 1
    return 0
