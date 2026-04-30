from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FuzzyRule:
    antecedents: tuple[tuple[str, str], ...]
    consequent_channel: str
    consequent_term: str
    label: str


def default_fuzzy_rules() -> list[FuzzyRule]:
    return [
        FuzzyRule(
            antecedents=(("trust", "high"), ("empathy", "high")),
            consequent_channel="cooperation",
            consequent_term="high",
            label="R1",
        ),
        FuzzyRule(
            antecedents=(("stress", "high"), ("frustration", "high")),
            consequent_channel="conflict",
            consequent_term="high",
            label="R2",
        ),
        FuzzyRule(
            antecedents=(("trust", "low"), ("frustration", "high")),
            consequent_channel="conflict",
            consequent_term="high",
            label="R3",
        ),
        FuzzyRule(
            antecedents=(("empathy", "medium"), ("stress", "low")),
            consequent_channel="cooperation",
            consequent_term="medium",
            label="R4",
        ),
        FuzzyRule(
            antecedents=(("trust", "medium"), ("frustration", "medium")),
            consequent_channel="cooperation",
            consequent_term="medium",
            label="R5",
        ),
        FuzzyRule(
            antecedents=(("stress", "high"), ("empathy", "low")),
            consequent_channel="conflict",
            consequent_term="high",
            label="R6",
        ),
        FuzzyRule(
            antecedents=(("trust", "high"), ("stress", "low")),
            consequent_channel="cooperation",
            consequent_term="high",
            label="R7",
        ),
        FuzzyRule(
            antecedents=(("empathy", "high"), ("frustration", "low")),
            consequent_channel="cooperation",
            consequent_term="high",
            label="R8",
        ),
        FuzzyRule(
            antecedents=(("trust", "low"), ("stress", "medium")),
            consequent_channel="conflict",
            consequent_term="medium",
            label="R9",
        ),
        FuzzyRule(
            antecedents=(("frustration", "medium"), ("stress", "medium")),
            consequent_channel="conflict",
            consequent_term="medium",
            label="R10",
        ),
    ]
