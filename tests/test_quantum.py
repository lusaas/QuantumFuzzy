from __future__ import annotations

from src.quantum.circuits import QuantumCircuitInput, build_quantum_fuzzy_circuit
from src.quantum.measurement import measure_quantum_features


def test_quantum_encoding_preserves_monotonicity() -> None:
    low_circuit = build_quantum_fuzzy_circuit(
        agent_a=QuantumCircuitInput(cooperation_tendency=0.2, conflict_tendency=0.2),
        agent_b=QuantumCircuitInput(cooperation_tendency=0.5, conflict_tendency=0.5),
        coupling_strength=0.0,
        use_entanglement=False,
    )
    high_circuit = build_quantum_fuzzy_circuit(
        agent_a=QuantumCircuitInput(cooperation_tendency=0.8, conflict_tendency=0.2),
        agent_b=QuantumCircuitInput(cooperation_tendency=0.5, conflict_tendency=0.5),
        coupling_strength=0.0,
        use_entanglement=False,
    )

    low_features = measure_quantum_features(low_circuit)
    high_features = measure_quantum_features(high_circuit)

    assert high_features.local_active_probabilities["a_cooperation_active"] > low_features.local_active_probabilities["a_cooperation_active"]
