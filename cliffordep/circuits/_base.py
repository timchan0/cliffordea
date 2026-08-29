import stim


def find_data_indices(inner_circuit: stim.Circuit) -> tuple[int, ...]:
    """Return the indices of the data qubits in ascending order."""
    for instruction in inner_circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            raise ValueError("Repeat blocks not supported.")
        if instruction.name == "MPP":
            return tuple(sorted(
                target.qubit_value for target in instruction.targets_copy()
                if target.qubit_value is not None
            ))
    raise ValueError("No MPP instruction found in inner circuit, so could not determine data indices.")


def find_stabilizer_generators(
        circuit: stim.Circuit,
        data_qubit_count: int,
) -> tuple[tuple[int, ...], ...]:
    """Return the stabilizer generators using qubit indices from `circuit`.
    
    :param circuit: A stim circuit containing a MPP instructions
        indicating the state's stabilizer generators.
    :param data_qubit_count: The number of data qubits in the circuit.
    :return stabilizer_generators: A tuple of tuples,
        where each inner tuple contains the indices of qubits
        that are part of a stabilizer generator.
        Each inner tuple is sorted in ascending order,
        but the outer tuple is not sorted.
    """
    result: set[tuple[int, ...]] = set()
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            raise ValueError("Repeat blocks not supported.")
        if instruction.name == "MPP":
            for target_group in instruction.target_groups():
                if len(target_group) != data_qubit_count:
                    result.add(tuple(sorted(
                        target.qubit_value for target in target_group
                        if target.qubit_value is not None
                    )))
    return tuple(result)


def find_logical_s_gate(circuit: stim.Circuit) -> stim.Circuit:
    """Return the logical S gate for a double-check circuit.

    :param circuit: A logical-Clifford-measurement circuit containing
        a logical S dagger,
        an X-parity measurement,
        and a logical S,
        among other instructions.
    :return logical_s: A stim circuit representing the logical S gate.
    """
    instructions_containing_s: list[stim.CircuitInstruction] = []
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            raise ValueError("Repeat blocks not supported.")
        if instruction.name in {"S", "S_DAG"}:
            instructions_containing_s.append(instruction)
    assert len(instructions_containing_s) % 2 == 0
    gate_type_count = len(set(instruction.name for instruction in instructions_containing_s))
    result = stim.Circuit()
    if gate_type_count == 2:
        *_, a, b = instructions_containing_s
        result.append(a)
        result.append(b)
    elif gate_type_count == 1:
        *_, a = instructions_containing_s
        result.append(a)
    else:
        raise ValueError("Could not find any S or S_DAG instructions in the circuit.")
    return result