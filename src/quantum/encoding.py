from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from src.quantum.circuits import QuantumCircuitInput, build_quantum_fuzzy_circuit
from src.quantum.measurement import QuantumMeasurementResult, measure_quantum_features


@dataclass(frozen=True)
class QuantumAgentEncoding:
    cooperation_tendency: float
    conflict_tendency: float


@dataclass
class QuantumEncodingResult:
    circuit: object
    measurements: QuantumMeasurementResult


class QuantumFuzzyEncoder:
    def __init__(self, quantum_config: Mapping[str, object]) -> None:
        self.quantum_config = quantum_config

    def encode_pair(
        self,
        agent_a: QuantumAgentEncoding,
        agent_b: QuantumAgentEncoding,
    ) -> QuantumEncodingResult:
        circuit = build_quantum_fuzzy_circuit(
            agent_a=QuantumCircuitInput(
                cooperation_tendency=agent_a.cooperation_tendency,
                conflict_tendency=agent_a.conflict_tendency,
            ),
            agent_b=QuantumCircuitInput(
                cooperation_tendency=agent_b.cooperation_tendency,
                conflict_tendency=agent_b.conflict_tendency,
            ),
            coupling_strength=float(self.quantum_config["coupling_strength"]),
            use_entanglement=bool(self.quantum_config["use_entanglement"]),
            use_discrete_entanglement=bool(self.quantum_config["use_discrete_entanglement"]),
        )
        measurements = measure_quantum_features(circuit, measurement_config=self.quantum_config)
        return QuantumEncodingResult(circuit=circuit, measurements=measurements)
