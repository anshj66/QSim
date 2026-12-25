# Circuit files

`circuit.to_json()` and `kf.save(circuit, "file.json")` write this format.

```json
{
  "format": "ketforge-circuit",
  "version": 1,
  "name": "bell",
  "num_qubits": 2,
  "num_clbits": 1,
  "registers": [{"name": "q", "kind": "quantum", "offset": 0, "size": 2}],
  "metadata": {},
  "operations": [
    {"op": "gate", "name": "h", "targets": [0]},
    {"op": "gate", "name": "x", "targets": [1], "controls": [0]},
    {"op": "measure", "qubit": 1, "clbit": 0},
    {"op": "gate", "name": "rz", "targets": [0], "params": [0.5],
     "condition": {"bits": [0], "value": 1}}
  ]
}
```

| `op` | Fields |
|---|---|
| `gate` | `name`, `targets`, optional `controls`, `params`. For `unitary`: `matrix` as rows of `[real, imaginary]` and an optional `label` |
| `measure` | `qubit`, `clbit` |
| `reset` | `qubit` |
| `barrier` | `qubits` |
| `if` | `condition`, `then`, `else` (lists of operations) |
| `while` | `condition`, `body`, `max_iterations` |

Any operation may carry a `condition`. Bit `bits[0]` is the lowest bit of `value`. Every
index is validated on loading, and nothing in a file is executed as code.

## OpenQASM 2

`kf.load("file.qasm")` and `ketforge convert a.qasm b.json` read OpenQASM 2: registers, the
`qelib1.inc` gates, custom gate definitions, `measure`, `reset`, `barrier` and `if`.
Export covers gates that have a QASM name. Structured control flow and custom matrices
have none, so use JSON for those.
