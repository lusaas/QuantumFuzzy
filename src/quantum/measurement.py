from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector

try:
    from qiskit_aer import AerSimulator
except Exception:  # pragma: no cover - optional runtime fallback
    AerSimulator = None


@dataclass
class QuantumMeasurementResult:
    statevector: np.ndarray
    local_active_probabilities: dict[str, float]
    joint_probabilities: dict[str, float]
    z_expectations: dict[str, float]

    def flatten(self) -> dict[str, float]:
        return {
            **{f"quantum_{key}": value for key, value in self.local_active_probabilities.items()},
            **{f"quantum_{key}": value for key, value in self.joint_probabilities.items()},
            **{f"quantum_{key}": value for key, value in self.z_expectations.items()},
        }


def _probability_of_one(probabilities: np.ndarray, qubit: int) -> float:
    total = 0.0
    for basis_index, probability in enumerate(probabilities):
        if (basis_index >> qubit) & 1:
            total += float(probability)
    return total


def _joint_probability(probabilities: np.ndarray, first_qubit: int, second_qubit: int) -> float:
    total = 0.0
    for basis_index, probability in enumerate(probabilities):
        if ((basis_index >> first_qubit) & 1) and ((basis_index >> second_qubit) & 1):
            total += float(probability)
    return total


def _z_expectation(probabilities: np.ndarray, qubit: int) -> float:
    expectation = 0.0
    for basis_index, probability in enumerate(probabilities):
        expectation += float(probability) * (1.0 if ((basis_index >> qubit) & 1) == 0 else -1.0)
    return expectation


def measure_quantum_features(
    circuit,
    measurement_config: Mapping[str, object] | None = None,
) -> QuantumMeasurementResult:
    measurement_config = measurement_config or {}
    backend_name = str(measurement_config.get("backend", "statevector"))
    exact_statevector = bool(measurement_config.get("measurement", {}).get("exact_statevector", True))
    if backend_name == "statevector" or exact_statevector:
        return _measure_from_statevector(circuit)
    return _measure_from_shots(
        circuit=circuit,
        shots=int(measurement_config.get("measurement", {}).get("shots", 1024)),
    )


def _measure_from_statevector(circuit) -> QuantumMeasurementResult:
    statevector = Statevector.from_instruction(circuit)
    amplitudes = np.asarray(statevector.data, dtype=complex)
    probabilities = np.abs(amplitudes) ** 2

    local_active_probabilities = {
        "a_cooperation_active": _probability_of_one(probabilities, 0),
        "a_conflict_active": _probability_of_one(probabilities, 1),
        "b_cooperation_active": _probability_of_one(probabilities, 2),
        "b_conflict_active": _probability_of_one(probabilities, 3),
    }
    joint_probabilities = {
        "joint_cooperation": _joint_probability(probabilities, 0, 2),
        "joint_conflict": _joint_probability(probabilities, 1, 3),
    }
    z_expectations = {
        "z_a_cooperation": _z_expectation(probabilities, 0),
        "z_a_conflict": _z_expectation(probabilities, 1),
        "z_b_cooperation": _z_expectation(probabilities, 2),
        "z_b_conflict": _z_expectation(probabilities, 3),
    }
    return QuantumMeasurementResult(
        statevector=amplitudes,
        local_active_probabilities=local_active_probabilities,
        joint_probabilities=joint_probabilities,
        z_expectations=z_expectations,
    )


def _measure_from_shots(circuit, shots: int) -> QuantumMeasurementResult:
    if AerSimulator is None:
        raise RuntimeError("qiskit-aer is required for shot-based quantum measurement.")

    measured = circuit.copy()
    measured.measure_all()
    simulator = AerSimulator()
    compiled = transpile(measured, simulator)
    result = simulator.run(compiled, shots=shots).result()
    counts = result.get_counts()

    probabilities = np.zeros(2 ** circuit.num_qubits, dtype=float)
    for bitstring, count in counts.items():
        normalized = bitstring.replace(" ", "")
        basis_index = int(normalized[::-1], 2)
        probabilities[basis_index] = count / shots

    local_active_probabilities = {
        "a_cooperation_active": _probability_of_one(probabilities, 0),
        "a_conflict_active": _probability_of_one(probabilities, 1),
        "b_cooperation_active": _probability_of_one(probabilities, 2),
        "b_conflict_active": _probability_of_one(probabilities, 3),
    }
    joint_probabilities = {
        "joint_cooperation": _joint_probability(probabilities, 0, 2),
        "joint_conflict": _joint_probability(probabilities, 1, 3),
    }
    z_expectations = {
        "z_a_cooperation": _z_expectation(probabilities, 0),
        "z_a_conflict": _z_expectation(probabilities, 1),
        "z_b_cooperation": _z_expectation(probabilities, 2),
        "z_b_conflict": _z_expectation(probabilities, 3),
    }
    amplitudes = np.sqrt(probabilities).astype(complex)
    return QuantumMeasurementResult(
        statevector=amplitudes,
        local_active_probabilities=local_active_probabilities,
        joint_probabilities=joint_probabilities,
        z_expectations=z_expectations,
    )
