from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit


@dataclass(frozen=True)
class QuantumCircuitInput:
    cooperation_tendency: float
    conflict_tendency: float


def mu_to_theta(mu: float) -> float:
    bounded_mu = float(np.clip(mu, 0.0, 1.0))
    return float(2.0 * np.arcsin(np.sqrt(bounded_mu)))


def build_quantum_fuzzy_circuit(
    agent_a: QuantumCircuitInput,
    agent_b: QuantumCircuitInput,
    coupling_strength: float,
    use_entanglement: bool = True,
    use_discrete_entanglement: bool = False,
) -> QuantumCircuit:
    circuit = QuantumCircuit(4, name="qf_encoding")
    inputs = (
        agent_a.cooperation_tendency,
        agent_a.conflict_tendency,
        agent_b.cooperation_tendency,
        agent_b.conflict_tendency,
    )
    for qubit, mu in enumerate(inputs):
        circuit.ry(mu_to_theta(mu), qubit)

    if use_entanglement and coupling_strength > 0.0:
        entanglement_angle = float(np.pi * coupling_strength)
        cooperative_cross = float((agent_a.cooperation_tendency + agent_b.cooperation_tendency) / 2.0)
        conflict_cross = float((agent_a.conflict_tendency + agent_b.conflict_tendency) / 2.0)
        circuit.cry(entanglement_angle * cooperative_cross, 0, 2)
        circuit.cry(entanglement_angle * cooperative_cross, 2, 0)
        circuit.crz(entanglement_angle * conflict_cross, 1, 3)
        circuit.crz(entanglement_angle * conflict_cross, 3, 1)
        if use_discrete_entanglement:
            circuit.cx(0, 2)
            circuit.cz(1, 3)
    return circuit
