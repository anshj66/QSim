# API reference

Generated from the docstrings by `scripts/make_api_reference.py`. Use `help()` in Python
for full descriptions.

## Top level: `ketforge`

ketforge: a from-scratch, verification-first quantum circuit simulator.

- **`Circuit`** (class): A sequence of operations on qubits and classical bits.
- **`Register`** (class): A named, contiguous block of qubits or classical bits. ``reg[i]`` is a global index.
- **`Gate`** (class): A unitary on ``num_qubits`` target qubits. Controls belong to the circuit operation.
- **`load(path) -> Circuit`**: Load a ``.json`` or ``.qasm`` file.
- **`save(circuit: Circuit, path) -> None`**: Write a circuit as JSON.
- **`simulate(circuit, noise=None, shots=None, seed=None, *, backend=auto, target_error=None, observables=None, **options) -> ketforge.backends.base.Result`**: Run a circuit and return a :class:`Result`.
- **`get_backend(name: str, **options) -> ketforge.backends.base.Backend`**: Create a backend by name.
- **`Result`** (class): Everything a run produced, with its accuracy stated explicitly.
- **`CostEstimate`** (class): Predicted cost of a run. ``seconds`` comes from this machine's calibration.
- **`StateVectorBackend`** (class): Stores all ``2^n`` amplitudes.
- **`DensityMatrixBackend`** (class): Stores all ``4^n`` entries of the density matrix.
- **`TrajectoryBackend`** (class): Stochastic simulation with ``2^n`` memory per trajectory.
- **`MPSBackend`** (class): Matrix product state engine.
- **`MatrixProductState`** (class): A matrix product state with an orthogonality centre and a truncation record.
- **`TensorNetworkBackend`** (class): Contracts the whole circuit at once. Exact, noiseless, for small circuits.
- **`StateVector`** (class): An n-qubit pure state. Index ``x`` has qubit ``q`` equal to bit ``q`` of ``x``.
- **`DensityMatrix`** (class): An n-qubit density matrix.
- **`NoiseModel`** (class): Ordered rules. Every matching rule is applied, right after its gate.
- **`ReadoutError`** (class): Classical assignment error. ``matrix[r, m]`` is P(record r | true outcome m).
- **`PauliString`** (class): A tensor product of I, X, Y, Z. The rightmost letter acts on qubit 0.
- **`PauliSum`** (class): A real linear combination of Pauli strings, such as a Hamiltonian.
- **`MatrixObservable`** (class): A Hermitian matrix acting on selected qubits. ``qubits[0]`` is the lowest bit.
- **`expectation(state, observable) -> float`**: <O> for a StateVector, DensityMatrix or matrix product state.
- **`measure(state, qubits, seed=None)`**: Projectively measure ``qubits``.
- **`sample_counts(probabilities, shots: int, seed=None) -> dict[str, int]`**: Sample a distribution of length 2^n and count bitstrings.
- **`partial_trace(state, trace_out) -> DensityMatrix`**: Trace out the listed qubits, keeping the others in ascending order.
- **`reduced_density_matrix(state, keep) -> DensityMatrix`**: Trace out every qubit not in ``keep``. ``keep[j]`` becomes qubit ``j``.
- **`von_neumann_entropy(state) -> float`**: -Tr(rho log2 rho). Zero for every pure state.
- **`purity(state) -> float`**: Tr(rho^2): 1 for a pure state, 1/2^n for the maximally mixed one.
- **`entanglement_entropy(state: StateVector, subsystem) -> float`**: Entropy of either side of a pure state's bipartition, in bits.
- **`concurrence(state) -> float`**: Wootters concurrence of a two-qubit state: 0 separable, 1 maximally entangled.
- **`state_fidelity(a, b) -> float`**: Squared fidelity between any mix of pure and mixed states.
- **`zero_state(num_qubits: int, dtype=<class numpy.complex128>) -> StateVector`**: 
- **`basis_state(num_qubits: int, label, dtype=<class numpy.complex128>) -> StateVector`**: Computational basis state from an index or a bitstring (qubit 0 rightmost).
- **`plus_state(num_qubits: int = 1, dtype=<class numpy.complex128>) -> StateVector`**: |+>^n, the uniform superposition.
- **`minus_state(num_qubits: int = 1, dtype=<class numpy.complex128>) -> StateVector`**: |->^n: amplitude sign is the parity of the basis index.
- **`bell_state(kind: str = phi+, dtype=<class numpy.complex128>) -> StateVector`**: One of the four Bell states.
- **`ghz_state(num_qubits: int, dtype=<class numpy.complex128>) -> StateVector`**: (|0...0> + |1...1>)/sqrt2.
- **`w_state(num_qubits: int, dtype=<class numpy.complex128>) -> StateVector`**: Equal superposition of the n basis states with exactly one 1.
- **`random_state(num_qubits: int, seed=None, dtype=<class numpy.complex128>) -> StateVector`**: Haar-random pure state: a normalized vector of complex Gaussians.
- **`random_unitary(dim: int, seed=None) -> np.ndarray`**: Haar-random unitary from the QR decomposition of a Gaussian matrix.
- **`get_memory_limit() -> int`**: The largest total allocation, in bytes, that ketforge will attempt.
- **`set_memory_limit(limit_bytes: int | None) -> None`**: Set the limit in bytes. ``None`` restores the default.
- **`KetforgeError`** (class): Base class for every ketforge error.
- **`ValidationError`** (class): An input is mathematically or structurally invalid.
- **`CircuitError`** (class): A circuit instruction refers to invalid qubits, bits or parameters.
- **`ChannelError`** (class): A noise channel is not a valid quantum channel.
- **`MemoryLimitError`** (class): An allocation would exceed the configured memory limit.
- **`UnsupportedError`** (class): A backend cannot run the requested circuit.

## Circuits: `ketforge.circuit`

Circuits: construction, control flow and file formats.

- **`Circuit(num_qubits: int = 0, num_clbits: int = 0, name: str = circuit)`**: A sequence of operations on qubits and classical bits.
  - `make_condition(self, bits, value: int = 1) -> Condition`: Condition on one bit, several bits, or a classical register.
  - `add(self, op: Operation) -> "Circuit"`: Append an operation after checking all of its indices.
  - `gate(self, gate, targets, controls=(), params=()) -> "Circuit"`: Append any gate by name or :class:`Gate`, with any number of controls.
  - `rz(self, theta, q)`: diag(e^(-i theta/2), e^(i theta/2)). See :meth:`p` for diag(1, e^(i theta)).
  - `p(self, theta, q)`: Phase gate diag(1, e^(i theta)).
  - `unitary(self, matrix, targets, controls=(), label=None) -> "Circuit"`: Arbitrary unitary. ``targets[0]`` is the least significant bit of the matrix index.
  - `measure(self, qubits, clbits) -> "Circuit"`: Measure qubits into classical bits, pairwise.
  - `measure_all(self) -> "Circuit"`: Measure qubit ``i`` into classical bit ``i``, adding bits if needed.
  - `when(self, bits, value: int = 1)`: Apply every operation added inside the ``with`` block only if the bits match.
  - `if_else(self, bits, value, then_body: "Circuit", else_body: "Circuit | None" = None) -> "Circuit"`: Classical branch. Bodies use the parent circuit's indices.
  - `while_loop(self, bits, value, body: "Circuit", max_iterations: int = 100) -> "Circuit"`: Repeat ``body`` while the bits hold ``value``. The cap guarantees termination.
  - `for_loop(self, iterations: int, body) -> "Circuit"`: Unroll a loop. ``body`` is a circuit, or a function from the index to a circuit.
  - `compose(self, other: "Circuit", qubits=None, clbits=None) -> "Circuit"`: Append ``other`` as a subcircuit; its qubit ``i`` becomes ``qubits[i]``.
  - `empty_like(self, name: str | None = None) -> "Circuit"`: Same registers, no operations.
  - `inverse(self) -> "Circuit"`: Reverse the order and invert each gate. Fails on measurement or control flow.
  - `controlled(self, num_controls: int = 1) -> "Circuit"`: Add controls to every gate. The new control qubits come after the existing ones.
  - `is_unitary`: property
  - `has_measurements`: property
  - `terminal_measurements(self) -> dict[int, int] | None`: ``{clbit: qubit}`` if every measurement is final and unconditional, else ``None``.
  - `count_ops(self) -> dict[str, int]`: Number of operations by name, including the bodies of control flow.
  - `num_gates`: Number of unitary gates, not counting barriers and measurements.
  - `depth(self) -> int`: Longest chain of dependent operations. Barriers align qubits but add no depth.
  - `draw(self) -> str`: Plain-text diagram.
- **`Register(name: str, offset: int, size: int, kind: str = quantum) -> None`**: A named, contiguous block of qubits or classical bits. ``reg[i]`` is a global index.
- **`Operation(*, condition: Condition | None = None) -> None`**: Base class. ``condition`` makes the operation classically controlled.
  - `qubits`: property
  - `clbits_read`: property
  - `clbits_written`: property
- **`GateOp(gate: Gate = None, targets: tuple[int, ...] = (), controls: tuple[int, ...] = (), *, condition: Condition | None = None) -> None`**: ``gate`` on ``targets``, applied where every one of ``controls`` is 1.
  - `qubits`: property
  - `name`: Conventional name: one leading ``c`` per control, for example ``ccx``.
  - `matrix(self)`: Full matrix on ``self.qubits`` with the controls as the lowest bits.
- **`Measure(qubit: int = 0, clbit: int = 0, *, condition: Condition | None = None) -> None`**: Measure(qubit: 'int' = 0, clbit: 'int' = 0, *, condition: 'Condition | None' = None)
  - `qubits`: property
  - `clbits_written`: property
- **`Reset(qubit: int = 0, *, condition: Condition | None = None) -> None`**: Return a qubit to |0>, whatever its state or entanglement.
  - `qubits`: property
- **`Barrier(on: tuple[int, ...] = (), *, condition: Condition | None = None) -> None`**: No effect on the state. Stops the optimizer from moving gates across it.
  - `qubits`: property
- **`Condition(bits: tuple[int, ...], value: int = 1) -> None`**: True when classical ``bits`` hold ``value``; ``bits[j]`` is bit ``j`` of the value.
- **`IfElse(then_body: tuple[Operation, ...] = (), else_body: tuple[Operation, ...] = (), *, condition: Condition | None = None) -> None`**: Run ``then_body`` if ``condition`` holds, otherwise ``else_body``.
  - `qubits`: property
  - `clbits_read`: property
  - `clbits_written`: property
- **`WhileLoop(body: tuple[Operation, ...] = (), max_iterations: int = 100, *, condition: Condition | None = None) -> None`**: Repeat ``body`` while ``condition`` holds, at most ``max_iterations`` times.
  - `qubits`: property
  - `clbits_read`: property
  - `clbits_written`: property
- **`load(path) -> Circuit`**: Load a ``.json`` or ``.qasm`` file.
- **`save(circuit: Circuit, path) -> None`**: Write a circuit as JSON.

## Gates: `ketforge.gates`

Gate definitions and the :class:`Gate` object.

- **`Gate(name: str, params=(), matrix=None, label: str | None = None)`**: A unitary on ``num_qubits`` target qubits. Controls belong to the circuit operation.
  - `matrix`: The unitary matrix (read-only).
  - `diagonal`: The diagonal if the gate is diagonal, else ``None``.
  - `is_diagonal`: property
- **`controlled_matrix(matrix: np.ndarray, num_controls: int) -> np.ndarray`**: Full matrix of a controlled gate on ``(controls..., targets...)``.
- **`is_unitary(matrix: np.ndarray, atol: float = 1e-10) -> bool`**: 

## States: `ketforge.state`

Quantum states: pure, mixed, and a library of common ones.

- **`StateVector(data, dtype=None, *, copy: bool = True, validate: bool = True)`**: An n-qubit pure state. Index ``x`` has qubit ``q`` equal to bit ``q`` of ``x``.
  - `zero(cls, num_qubits: int, dtype=<class numpy.complex128>) -> "StateVector"`: The initial state |0...0>.
  - `normalized(cls, data, dtype=<class numpy.complex128>) -> "StateVector"`: Build a state from an unnormalized vector.
  - `dtype`: property
  - `dim`: property
  - `probabilities(self, qubits=None) -> np.ndarray`: Outcome probabilities, optionally marginalized to ``qubits``.
  - `inner(self, other: "StateVector") -> complex`: <self|other>.
  - `fidelity(self, other: "StateVector") -> float`: |<self|other>|^2, the squared convention.
  - `tensor(self, other: "StateVector") -> "StateVector"`: ``other`` is placed on the higher-numbered qubits.
  - `measure(self, qubits, seed=None)`: Collapse a copy of the state. Returns ``(outcome_bits, new_state)``.
  - `evolve(self, circuit) -> "StateVector"`: Apply a measurement-free circuit and return the new state.
- **`DensityMatrix(data, dtype=None, *, copy: bool = True, validate: bool = True)`**: An n-qubit density matrix.
  - `mixture(cls, weights, states) -> "DensityMatrix"`: sum_i w_i |psi_i><psi_i| for probabilities ``weights``.
  - `dtype`: property
  - `dim`: property
  - `matrix`: The matrix as a ``2^n x 2^n`` view.
  - `hermiticity_error(self) -> float`: Largest entry of |rho - rho^dagger|.
  - `check_valid(self, atol: float | None = None) -> None`: Raise unless trace is 1 and the matrix is Hermitian and positive.
  - `purity(self) -> float`: Tr(rho^2).
  - `partial_trace(self, keep) -> "DensityMatrix"`: Reduced state of the qubits in ``keep``; ``keep[j]`` becomes qubit ``j``.
- **`bitstring(index: int, num_qubits: int) -> str`**: Label of a basis state. Qubit 0 is the rightmost character.
- **`index_of(label, num_qubits: int) -> int`**: Inverse of :func:`bitstring`. Also accepts an integer index.
- **`zero_state(num_qubits: int, dtype=<class numpy.complex128>) -> StateVector`**: 
- **`basis_state(num_qubits: int, label, dtype=<class numpy.complex128>) -> StateVector`**: Computational basis state from an index or a bitstring (qubit 0 rightmost).
- **`plus_state(num_qubits: int = 1, dtype=<class numpy.complex128>) -> StateVector`**: |+>^n, the uniform superposition.
- **`minus_state(num_qubits: int = 1, dtype=<class numpy.complex128>) -> StateVector`**: |->^n: amplitude sign is the parity of the basis index.
- **`bell_state(kind: str = phi+, dtype=<class numpy.complex128>) -> StateVector`**: One of the four Bell states.
- **`ghz_state(num_qubits: int, dtype=<class numpy.complex128>) -> StateVector`**: (|0...0> + |1...1>)/sqrt2.
- **`w_state(num_qubits: int, dtype=<class numpy.complex128>) -> StateVector`**: Equal superposition of the n basis states with exactly one 1.
- **`random_state(num_qubits: int, seed=None, dtype=<class numpy.complex128>) -> StateVector`**: Haar-random pure state: a normalized vector of complex Gaussians.
- **`random_unitary(dim: int, seed=None) -> np.ndarray`**: Haar-random unitary from the QR decomposition of a Gaussian matrix.

## Observables and entanglement: `ketforge.observables`

Observables, expectation values and state analysis.

- **`PauliString(label: str)`**: A tensor product of I, X, Y, Z. The rightmost letter acts on qubit 0.
  - `from_dict(cls, num_qubits: int, letters: dict[int, str]) -> "PauliString"`: ``PauliString.from_dict(5, {0: 'Z', 3: 'X'})`` is ``IXIIZ``.
  - `num_qubits`: property
  - `support`: property
  - `matrix(self) -> np.ndarray`: Dense matrix, for small systems.
  - `phases(self, dim: int) -> np.ndarray`: ``P|x> = phases[x] |x ^ x_mask>``.
- **`PauliSum(terms)`**: A real linear combination of Pauli strings, such as a Hamiltonian.
  - `num_qubits`: property
  - `ground_energy(self) -> float`: Smallest eigenvalue by exact diagonalization, for small systems.
  - `bound(self) -> float`: Upper bound on the operator norm: the sum of |coefficients|.
- **`MatrixObservable(matrix, qubits)`**: A Hermitian matrix acting on selected qubits. ``qubits[0]`` is the lowest bit.
- **`as_observable(observable)`**: Accept a label, a dict of labels, or an observable object.
- **`expectation(state, observable) -> float`**: <O> for a StateVector, DensityMatrix or matrix product state.
- **`observable_bound(observable) -> float`**: 
- **`reduced_density_matrix(state, keep) -> DensityMatrix`**: Trace out every qubit not in ``keep``. ``keep[j]`` becomes qubit ``j``.
- **`partial_trace(state, trace_out) -> DensityMatrix`**: Trace out the listed qubits, keeping the others in ascending order.
- **`von_neumann_entropy(state) -> float`**: -Tr(rho log2 rho). Zero for every pure state.
- **`purity(state) -> float`**: Tr(rho^2): 1 for a pure state, 1/2^n for the maximally mixed one.
- **`schmidt_coefficients(state: StateVector, subsystem) -> np.ndarray`**: Schmidt coefficients across the cut subsystem | rest, from an SVD.
- **`entanglement_entropy(state: StateVector, subsystem) -> float`**: Entropy of either side of a pure state's bipartition, in bits.
- **`state_fidelity(a, b) -> float`**: Squared fidelity between any mix of pure and mixed states.
- **`fidelity_by_definition(a: DensityMatrix, b: DensityMatrix) -> float`**: (Tr sqrt(sqrt(a) b sqrt(a)))^2 with SciPy's matrix square root, for cross-checks.
- **`trace_distance(a, b) -> float`**: Half the trace norm of the difference.
- **`concurrence(state) -> float`**: Wootters concurrence of a two-qubit state: 0 separable, 1 maximally entangled.
- **`mutual_information(state, a, b) -> float`**: S(A) + S(B) - S(AB) in bits.

## Measurement: `ketforge.measurement`

Computational-basis measurement: sampling, collapse and sampling error.

- **`sample_counts(probabilities, shots: int, seed=None) -> dict[str, int]`**: Sample a distribution of length 2^n and count bitstrings.
- **`sample_indices(probabilities, shots: int, rng) -> np.ndarray`**: Draw basis-state indices by inverting the cumulative distribution.
- **`measure(state, qubits, seed=None)`**: Projectively measure ``qubits``.
- **`project(state, qubits, outcome)`**: The normalized state after observing ``outcome`` on ``qubits``.
- **`validate_shots(shots) -> int`**: 
- **`sampling_standard_error(probability: float, shots: int) -> float`**: Standard error of an estimated probability.
- **`worst_case_sampling_error(shots: int) -> float`**: Largest possible standard error of any estimated probability, at p = 1/2.

## Noise: `ketforge.noise`

Noise channels and noise models.

- **`KrausChannel(kraus, name: str = kraus, parameters: dict | None = None)`**: A completely positive, trace-preserving map, validated when it is created.
  - `mixed_unitary`: property
  - `is_identity`: property
  - `is_diagonal`: Whether the superoperator is diagonal, as it is for pure dephasing.
  - `superoperator(self) -> np.ndarray`: Matrix acting on the vectorized state, with column bits below row bits.
  - `choi(self) -> np.ndarray`: Choi matrix sum_ij |i><j| (x) E(|i><j|). Positive if and only if E is CP.
  - `apply(self, rho: np.ndarray) -> np.ndarray`: Direct application to a dense matrix, used for checks.
  - `compose(self, then: "KrausChannel") -> "KrausChannel"`: The channel that applies ``self`` first and ``then`` second.
  - `from_superoperator(cls, superop: np.ndarray, name=channel) -> "KrausChannel"`: Recover at most 4^k Kraus operators from the eigenvectors of the Choi matrix.
  - `process_fidelity(self, unitary=None) -> float`: Entanglement fidelity with a target unitary, the identity by default.
  - `average_gate_fidelity(self, unitary=None) -> float`: (d F_process + 1) / (d + 1).
  - `tensor(self, other: "KrausChannel") -> "KrausChannel"`: Independent channels; ``other`` acts on the higher qubits.
- **`ReadoutError(p1_given_0: float, p0_given_1: float | None = None)`**: Classical assignment error. ``matrix[r, m]`` is P(record r | true outcome m).
  - `is_trivial`: property
- **`NoiseModel(name: str = noise)`**: Ordered rules. Every matching rule is applied, right after its gate.
  - `add_channel(self, channel: KrausChannel, gates=None, *, arity: int | None = None, qubits=None) -> "NoiseModel"`: Attach ``channel`` to matching gates.
  - `add_readout_error(self, error: ReadoutError, qubits=None) -> "NoiseModel"`: Set the readout error of the listed qubits, or of all qubits.
  - `uniform(cls, one_qubit: KrausChannel | None = None, two_qubit: KrausChannel | None = None, readout: ReadoutError | None = None) -> "NoiseModel"`: The common case: one channel for 1-qubit gates and one for 2-qubit gates.
  - `channels_for(self, op: GateOp) -> list[tuple[KrausChannel, tuple[int, ...]]]`: Channels to apply after ``op``, each with the qubits it acts on.
  - `has_readout_error`: property
  - `is_trivial`: property
- **`bit_flip(p: float) -> KrausChannel`**: X with probability p. Shrinks <Y> and <Z> by 1 - 2p.
- **`phase_flip(p: float) -> KrausChannel`**: Z with probability p. Shrinks <X> and <Y> by 1 - 2p.
- **`bit_phase_flip(p: float) -> KrausChannel`**: Y with probability p. Shrinks <X> and <Z> by 1 - 2p.
- **`depolarizing(p: float, num_qubits: int = 1) -> KrausChannel`**: A uniformly random non-identity Pauli error with total probability p.
- **`amplitude_damping(gamma: float) -> KrausChannel`**: |1> decays to |0> with probability gamma. Coherence shrinks by sqrt(1 - gamma).
- **`phase_damping(lam: float) -> KrausChannel`**: Populations are kept and coherence shrinks by sqrt(1 - lambda).
- **`thermal_relaxation(t1: float, t2: float, time: float, excited_population: float = 0.0) -> KrausChannel`**: Relaxation for a duration ``time`` with time constants T1 and T2.

## Backends: `ketforge.backends`

Simulation engines behind one contract.

- **`Backend()`**: Interface shared by all engines.
  - `supports(self, circuit, noise=None) -> Support`: Whether this backend can run the circuit, with a reason if it cannot.
  - `estimate(self, circuit, noise=None, **options) -> CostEstimate`: Predicted time, memory and error. Does not run the circuit.
  - `run(self, circuit, noise=None, shots=None, seed=None, **options) -> Result`: Simulate the circuit.
- **`Result(backend: str, num_qubits: int, precision: str, seed: int | None, runtime_seconds: float, memory_bytes: int, state: object = None, counts: dict[str, int] | None = None, shots: int | None = None, probabilities: dict[str, float] | None = None, expectations: dict[str, float] | None = None, expectation_errors: dict[str, float] | None = None, sampling_error: float = 0.0, truncation_error: float = 0.0, numerical_error: float = 0.0, state_exact: bool = True, metadata: dict = <factory>) -> None`**: Everything a run produced, with its accuracy stated explicitly.
  - `exact`: property
  - `accuracy`: One-line description of what kind of answer this is.
  - `to_dict(self) -> dict`: JSON-friendly summary. The state itself is left out.
- **`Support(ok: bool, reason: str = ) -> None`**: Whether a backend can run a circuit. Truthy when it can.
- **`CostEstimate(backend: str, seconds: float, memory_bytes: int, sampling_error: float = 0.0, truncation_error: float = 0.0, complexity: str = , details: dict = <factory>) -> None`**: Predicted cost of a run. ``seconds`` comes from this machine's calibration.
- **`StateVectorBackend(dtype=<class numpy.complex128>, kernels: str = auto, fusion: int = 0, device: str = cpu)`**: Stores all ``2^n`` amplitudes.
  - `supports(self, circuit, noise=None) -> Support`: Whether this backend can run the circuit, with a reason if it cannot.
  - `estimate(self, circuit, noise=None, **options) -> CostEstimate`: Predicted time, memory and error. Does not run the circuit.
  - `run(self, circuit, noise=None, shots=None, seed=None, *, observables=None, initial_state=None, keep_state=True) -> Result`: Simulate the circuit.
- **`DensityMatrixBackend(dtype=<class numpy.complex128>, kernels: str = auto)`**: Stores all ``4^n`` entries of the density matrix.
  - `supports(self, circuit, noise=None) -> Support`: Whether this backend can run the circuit, with a reason if it cannot.
  - `estimate(self, circuit, noise=None, **options) -> CostEstimate`: Predicted time, memory and error. Does not run the circuit.
  - `run(self, circuit, noise=None, shots=None, seed=None, *, observables=None, initial_state=None, keep_state=True) -> Result`: Simulate the circuit.
  - `apply_channel(self, rho, channel, qubits, n)`: Apply a channel in place as a matrix on (column bits, row bits).
- **`TrajectoryBackend(dtype=<class numpy.complex128>, kernels: str = auto)`**: Stochastic simulation with ``2^n`` memory per trajectory.
  - `supports(self, circuit, noise=None) -> Support`: Whether this backend can run the circuit, with a reason if it cannot.
  - `estimate(self, circuit, noise=None, *, trajectories: int = 1000, **options) -> CostEstimate`: Predicted time, memory and error. Does not run the circuit.
  - `run(self, circuit, noise=None, shots=None, seed=None, *, observables=None, trajectories=None, initial_state=None, return_density=False) -> Result`: Run ``trajectories`` independent trajectories.
- **`MPSBackend(max_bond: int | None = None, cutoff: float = 0.0, dtype=<class numpy.complex128>)`**: Matrix product state engine.
  - `supports(self, circuit, noise=None) -> Support`: Whether this backend can run the circuit, with a reason if it cannot.
  - `estimate(self, circuit, noise=None, *, trajectories=None, **options) -> CostEstimate`: Predicted time, memory and error. Does not run the circuit.
  - `run(self, circuit, noise=None, shots=None, seed=None, *, observables=None, trajectories=None, keep_state=True) -> Result`: Simulate the circuit.
- **`MatrixProductState(num_qubits: int, max_bond: int | None = None, cutoff: float = 0.0, dtype=<class numpy.complex128>)`**: A matrix product state with an orthogonality centre and a truncation record.
  - `bond_dimensions`: property
  - `max_bond_dimension`: property
  - `nbytes`: property
  - `is_exact`: property
  - `fidelity_estimate`: Product of (1 - discarded weight). Accurate when truncations are independent.
  - `truncation_error`: property
  - `state_error_bound`: Rigorous bound on the 2-norm distance to the exact state (up to phase and rounding).
  - `apply_1q(self, matrix, site: int) -> None`: Local unitaries keep every canonical condition, so the centre stays put.
  - `apply(self, matrix, qubits) -> None`: Apply a unitary to any qubits; ``qubits[j]`` is bit ``j`` of the matrix index.
  - `local_density(self, site: int) -> np.ndarray`: Reduced 2x2 density matrix of one qubit.
  - `measure(self, site: int, u: float) -> int`: Measure one qubit using the uniform random number ``u``, and collapse.
  - `apply_kraus(self, kraus, site: int, u: float) -> int`: Sample one single-qubit Kraus operator and apply it at the centre.
  - `sample(self, shots: int, rng) -> np.ndarray`: Independent samples as an array (shots, n) of bits, in O(n chi^2) per shot.
  - `schmidt_values(self, cut: int) -> np.ndarray`: Schmidt coefficients between qubits 0..cut and the rest.
  - `canonical_error(self) -> float`: Largest violation of the isometry conditions, for tests.
- **`TensorNetworkBackend()`**: Contracts the whole circuit at once. Exact, noiseless, for small circuits.
  - `supports(self, circuit, noise=None) -> Support`: Whether this backend can run the circuit, with a reason if it cannot.
  - `estimate(self, circuit, noise=None, **options) -> CostEstimate`: Predicted time, memory and error. Does not run the circuit.
  - `run(self, circuit, noise=None, shots=None, seed=None, *, observables=None) -> Result`: Simulate the circuit.
- `BACKENDS`
- **`get_backend(name: str, **options) -> ketforge.backends.base.Backend`**: Create a backend by name.

## Optimization: `ketforge.optimization`

Circuit optimization. Every pass preserves the unitary up to a global phase.

- **`optimize(circuit, level: int = 2, max_rounds: int = 20)`**: Apply the passes until nothing changes.
- **`fuse_blocks(circuit, max_qubits: int = 4)`**: Greedy fusion into unitaries on at most ``max_qubits`` qubits.
- **`cancel_and_merge(circuit)`**: Cancel inverse pairs and merge rotations, looking past gates that commute.
- **`remove_identities(circuit)`**: Drop gates that act as the identity.
- **`merge_single_qubit_runs(circuit)`**: Replace each run of two or more single-qubit gates by one gate.
- **`simplify_conjugations(circuit)`**: H(t) CX(c,t) H(t) -> CZ(c,t) and H(t) CZ(c,t) H(t) -> CX(c,t), saving two gates.
- **`commutes(a: GateOp, b: GateOp) -> bool`**: Whether two gates commute, decided by multiplying their matrices.

## Routing: `ketforge.routing`

Mapping circuits onto devices with limited connectivity.

- **`CouplingMap(num_qubits: int, edges)`**: Which pairs of physical qubits can interact.
- **`RoutedCircuit(circuit: Circuit, initial_layout: tuple[int, ...], final_layout: tuple[int, ...], swaps_added: int) -> None`**: ``initial_layout[q]`` and ``final_layout[q]`` are physical positions of logical qubit q.
- **`route(circuit: Circuit, coupling: CouplingMap, initial_layout=None, seed: int = 0, trials: int = 5) -> RoutedCircuit`**: Map a circuit onto a device and return the best of several seeded attempts.
- **`respects(circuit: Circuit, coupling: CouplingMap) -> bool`**: Whether every multi-qubit gate acts on a connected pair.
- **`decompose_wide_gates(circuit: Circuit) -> Circuit`**: Rewrite ccx, ccz and cswap with one- and two-qubit gates.
- **`swaps_to_cx(circuit: Circuit) -> Circuit`**: Replace every SWAP by three CX gates, for devices without a native SWAP.

## Planner: `ketforge.planner`

Automatic choice of simulation method, with an error budget and an explanation.

- **`Planner(config: PlannerConfig | None = None, cost_model=None, **changes)`**: Plans and runs simulations.
  - `plan(self, circuit, noise=None, shots=None, seed=None, *, target_error=None, observables=None) -> Plan`: Decide without running the full simulation. Pilot runs may take place.
  - `run(self, circuit, noise=None, shots=None, seed=None, *, target_error=None, observables=None) -> Result`: Plan, run, and attach the plan as ``result.metadata['plan']``.
- **`PlannerConfig(confidence: float = 0.95, pilot_trajectories: int = 100, probe_trajectories: int = 4, cutoffs: tuple = (1e-10, 1e-07, 1e-05, 0.0001, 0.001), prior_weight: float = 2.0, default_error: float = 0.01, exact_slack_seconds: float = 0.05, use_pilot: bool = True, use_entanglement: bool = True, adaptive_allocation: bool = True) -> None`**: Settings of the planner. The three switches exist for the ablation study.
- **`Plan(backend: str, options: dict, trajectories: int | None, seed: int, target_error: float | None, confidence: float, predicted: CostEstimate, error_budget: dict, candidates: tuple[Candidate, ...], reason: str, pilot: dict = <factory>, calibration: str = ) -> None`**: Plan(backend: 'str', options: 'dict', trajectories: 'int | None', seed: 'int', target_error: 'float | None', confidence: 'float', predicted: 'CostEstimate', error_budget: 'dict', candidates: 'tuple[Candidate, ...]', reason: 'str', pilot: 'dict' = <factory>, calibration: 'str' = '')
  - `explain(self) -> str`: Human-readable account of the decision.
- **`Candidate(backend: str, feasible: bool, estimate: CostEstimate | None = None, trajectories: int | None = None, options: dict = <factory>, truncation_bias: float = 0.0, note: str = ) -> None`**: One method considered by the planner.
- **`CostModel(data: dict, source: str = given)`**: Interpolates a calibration table. All times are in seconds.
  - `with_corrections(self, corrections: dict) -> "CostModel"`: The same table with a multiplicative factor per method.
  - `gate(self, key, m: float) -> float`: One gate of the given kind (see :func:`features.gate_kind`) on 2^m amplitudes.
  - `tensor(self, kind: str, left: float, right: float) -> float`: One MPS step between bonds of dimension ``left`` and ``right``.
  - `trajectory_batch(self, features, n: int, size: int, observable_terms: int = 0) -> float`: Seconds for one batch of ``size`` trajectories.
  - `work_seconds(self, work) -> float`: Price a list of ``(kind, left bond, right bond)`` steps.
  - `mps(self, circuit, noise=None, *, trajectories=None, max_bond=None, cutoff=0.0, assume: str = structure) -> CostEstimate`: Cost from a bond-dimension profile that is known before running.
- **`calibrate(save: bool = True, progress=None, passes: int = 3, pause: float = 5.0) -> "CostModel"`**: Time the kernels on this machine. Takes about half a minute.
- **`calibration_path() -> Path`**: Where the table for this machine is stored.
- **`get_cost_model() -> CostModel`**: This machine's table if one was measured, otherwise the shipped reference table.
- **`set_cost_model(model: CostModel | None) -> None`**: Use a given model, or ``None`` to load it from disk again.
- **`CircuitFeatures(num_qubits: int, num_gates: int, num_multi_qubit_gates: int, neighbour_fraction: float, gates: Counter, density: Counter, merges: Counter, channels: Counter, num_channels: int, expected_noise_events: float, dynamic: bool) -> None`**: CircuitFeatures(num_qubits: 'int', num_gates: 'int', num_multi_qubit_gates: 'int', neighbour_fraction: 'float', gates: 'Counter', density: 'Counter', merges: 'Counter', channels: 'Counter', num_channels: 'int', expected_noise_events: 'float', dynamic: 'bool')
- **`extract(circuit, noise=None) -> CircuitFeatures`**: 

## Algorithms: `ketforge.algorithms`

Quantum algorithms built only on ketforge circuits and backends.

- **`superdense_circuit(message: str) -> Circuit`**: Circuit for a two-character message such as ``'10'``; the counts equal the message.
- **`send(message: str, shots: int = 1, seed=None, noise=None, backend=None) -> dict[str, int]`**: Transmit a message and return Bob's counts.
- **`teleportation_circuit(prepare: Circuit | None = None) -> Circuit`**: Three-qubit circuit. ``prepare`` is an optional one-qubit circuit making |psi>.
- **`teleport(state: StateVector, seed=None) -> TeleportationResult`**: Teleport a one-qubit state once, with a random measurement outcome.
- **`average_fidelity(state: StateVector, noise=None) -> float`**: Fidelity averaged exactly over all four outcomes, optionally with noise.
- **`deutsch_jozsa(table) -> DeutschJozsaResult`**: Decide for a truth table of length 2^n that is constant or balanced.
- **`bernstein_vazirani(oracle: Circuit) -> BernsteinVaziraniResult`**: Recover the secret of any oracle of the form s.x. Only the oracle is used.
- **`secret_oracle(secret: str) -> Circuit`**: |x>|y> -> |x>|y xor s.x>. The rightmost character of ``secret`` is qubit 0.
- **`simon(oracle: Circuit, seed=None, max_queries: int | None = None) -> SimonResult`**: Recover the period. The candidate is verified with two further oracle calls.
- **`simon_oracle(secret: str, mask: int = 0) -> Circuit`**: A two-to-one function with period ``secret``: |x>|0> -> |x>|f(x)>.
- **`qft_circuit(num_qubits: int, swaps: bool = True, approximation_degree: int = 0) -> Circuit`**: QFT on qubits 0..n-1.
- **`inverse_qft_circuit(num_qubits: int, swaps: bool = True) -> Circuit`**: 
- **`phase_estimation(unitary, num_counting: int, prepare: Circuit | None = None) -> PhaseEstimationResult`**: 
- **`phase_estimation_circuit(unitary, num_counting: int, prepare: Circuit | None = None, measure: bool = True) -> Circuit`**: Counting qubits are 0..t-1 and the system follows them.
- **`ideal_distribution(phi: float, num_counting: int) -> np.ndarray`**: Analytic outcome distribution for an exact eigenstate with phase ``phi``.
- **`grover_search(num_qubits: int, marked, iterations: int | None = None) -> GroverResult`**: Search for ``marked`` indices. The oracle is the only place that uses them.
- **`quantum_counting(num_qubits: int, marked, num_counting: int) -> CountingResult`**: Estimate ``len(marked)``. The marked items are used only to build the oracle.
- **`amplitude_estimation(a_circuit: Circuit, objective: int, num_counting: int) -> AmplitudeEstimationResult`**: Canonical estimation with phase estimation on ``num_counting`` extra qubits.
- **`maximum_likelihood_estimation(a_circuit: Circuit, objective: int, powers=(0, 1, 2, 4, 8), shots: int = 100, seed=None) -> AmplitudeEstimationResult`**: Estimate a from samples of Q^m A, where P(1) = sin^2((2m+1) theta).
- **`expectation_circuit(probabilities, values) -> tuple[Circuit, int]`**: Circuit A whose objective qubit is 1 with probability sum_i p_i v_i, for 0 <= v_i <= 1.
- **`exact_amplitude(a_circuit: Circuit, objective: int) -> float`**: The true value, from the simulator, for checking.
- **`vqe(hamiltonian, ansatz, initial, noise=None, max_iterations: int = 200, tolerance: float = 1e-10) -> VQEResult`**: Minimize the energy with BFGS and parameter-shift gradients.
- **`hardware_efficient_ansatz(num_qubits: int, layers: int)`**: RY rotations and CX ladders. Returns ``(function of parameters -> Circuit, count)``.
- **`transverse_ising(num_qubits: int, coupling: float = 1.0, field_strength: float = 1.0) -> PauliSum`**: H = -J sum Z_i Z_(i+1) - h sum X_i on an open chain.
- `H2_HAMILTONIAN`
- `H2_NUCLEAR_REPULSION`
- **`qaoa_maxcut(num_nodes: int, edges, layers: int = 1, restarts: int = 5, seed=None) -> QAOAResult`**: Optimize the angles from several random starts and compare with brute force.
- **`qaoa_circuit(num_nodes: int, edges, gammas, betas) -> Circuit`**: 
- **`factor(number: int, seed=None, max_attempts: int = 10, shots: int = 8, allow_shortcuts: bool = True) -> FactorResult`**: Find a nontrivial factorization.
- **`find_period(a: int, modulus: int, shots: int = 8, seed=None) -> PeriodResult`**: Run the quantum part and return the most frequently supported period.
- **`period_finding_circuit(a: int, modulus: int, precision: int | None = None) -> Circuit`**: Semiclassical phase estimation of multiplication by ``a`` with one control qubit.
- **`bit_oracle(table) -> Circuit`**: |x>|y> -> |x>|y xor f(x)> for any truth table ``table[x]`` of length 2^n.
- **`phase_oracle(num_qubits: int, marked) -> Circuit`**: |x> -> -|x> for every marked x.
- **`query_counts(num_qubits: int) -> list[dict]`**: Oracle queries for a problem on ``num_qubits`` input bits.

## Verification: `ketforge.verification`

Independent checks: a naive oracle, symbolic proofs, equivalence tests, other simulators.

- **`circuit_unitary(circuit, kernels: str = auto) -> np.ndarray`**: Full unitary from the production kernels: all basis states evolve as one batch.
- **`equivalent(a, b, atol: float = 1e-09) -> bool`**: Whether two unitary circuits agree up to global phase.
- **`equivalent_after_routing(original, routed, initial_layout, final_layout, atol: float = 1e-09) -> bool`**: Check a routed circuit against the original one.
- **`phase_overlap(u: np.ndarray, v: np.ndarray) -> float`**: |Tr(U^dagger V)| / dim. Equals 1 exactly when U and V agree up to a phase.
- **`state_difference(a, b) -> float`**: 2-norm distance between two states after removing the global phase.

## Exact noisy references: `ketforge.verification.propagation`

Exact noisy expectation values in the Heisenberg picture.

- **`adjoint_transfer(kraus) -> np.ndarray`**: T[q, p]: coefficient of string q in sum_i K_i^dagger P_p K_i. Always real.
- **`propagate(circuit, observable, noise=None, max_terms: int = 2000000) -> float`**: <observable> after ``circuit`` with ``noise``, starting from |0...0>.

## Benchmark circuits: `ketforge.benchmarks`

Benchmark circuits and a harness that checks every result it times.

- `FAMILIES`
- **`brickwork(num_qubits: int, depth: int, seed=0, entangler: str = cz, angle: float = 3.141592653589793) -> Circuit`**: Layers of Haar-random single-qubit gates followed by alternating nearest-neighbour gates.
- **`ghz(num_qubits: int) -> Circuit`**: 
- **`qft(num_qubits: int, seed=0) -> Circuit`**: QFT applied to a random basis state, so the input is not trivial.
- **`qaoa_ring(num_qubits: int, layers: int = 2, seed=0) -> Circuit`**: QAOA for MaxCut on a ring with random angles.
- **`ising_trotter(num_qubits: int, steps: int, dt: float = 0.2, field: float = 1.0) -> Circuit`**: First-order Trotter evolution of the transverse-field Ising chain.
- **`hardware_efficient(num_qubits: int, layers: int, seed=0) -> Circuit`**: RY-RZ rotations and a CX ladder, as used in variational algorithms.
- **`random_circuit(num_qubits: int, num_gates: int, seed=0, max_controls: int = 2) -> Circuit`**: Gates drawn from the whole library with random controls. Used mostly by tests.
- **`random_pairs(num_qubits: int, depth: int, seed=0) -> Circuit`**: Like :func:`brickwork`, but each layer couples a random pairing of all qubits.

## Benchmark harness: `ketforge.benchmarks.harness`

Benchmark harness.

- **`thread_count() -> int`**: 
- **`environment() -> dict`**: Hardware and software record stored with every result.
- **`phase_distance(a: np.ndarray, b: np.ndarray) -> float`**: min over phases of |a - e^(i t) b|, for normalized states.
- **`make_circuit(spec: dict) -> Circuit`**: Build a circuit from ``{'family': ..., **arguments}`` or ``{'qasm': path}``.
- **`run_job(job: dict, timeout: float = 1800) -> dict`**: Run a worker process and return its record, or a record of its failure.
- **`run_suite(specs, engines, repetitions: int = 5, warmups: int = 1, output=None, progress=<built-in function print>) -> list[dict]`**: Benchmark every engine on every circuit.
- **`default_specs(sizes, depth: int = 20) -> list[dict]`**: 
- **`summarize(records) -> str`**: Markdown table of median times in seconds. Invalid timings are marked, not hidden.
- **`load_records(folder) -> list[dict]`**: 

## Visualization: `ketforge.visualization`

Text diagrams, and optional Matplotlib plots.

- **`draw(circuit, max_width: int = 110) -> str`**: One row per qubit, time running to the right. ``*`` marks a control.
- **`plot_outcomes(result, ax=None, top: int = 16)`**: Bars for sampled frequencies, with one-sigma error bars, or for exact probabilities.
- **`plot_density_matrix(rho, ax=None)`**: Magnitudes of the entries of a density matrix, for up to 6 qubits.
- **`plot_bloch(state, qubit: int = 0, ax=None)`**: Bloch vector of one qubit inside the unit sphere.
- **`bloch_vector(state, qubit: int = 0) -> np.ndarray`**: (x, y, z) of one qubit, after tracing out the others.

## Website: `ketforge.web`

A local website for building and running circuits: ``ketforge web``.

- **`serve(port: int = 8000, open_browser: bool = True) -> None`**: Run the site until Ctrl+C.
- **`create_server(port: int = 8000, attempts: int = 20) -> ThreadingHTTPServer`**: Bind the first free port from ``port`` on. Port 0 lets the system choose.

