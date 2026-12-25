# The website

`ketforge web` starts a small server on your computer and opens the page in your browser.
Keep the terminal window open while you use it, and press Ctrl+C there to stop.

On Windows you can double-click `start_website.bat` in the project folder instead. The first
start creates a private environment in `.venv` and installs ketforge into it, which needs an
internet connection. Later starts are quick and work offline.

## What you can do

- **Build a circuit.** Pick a gate, then click a wire. For gates on several qubits, click the
  control first and then the target, in the same column. `Erase`, the Delete key and `Undo`
  take gates away again. Angles are in units of pi.
- **Start from an example**, such as a Bell pair or Grover's search.
- **Read the outcomes.** Blue bars are exact probabilities. Bronze marks show the share of
  simulated shots. With a sampling method there is no exact value, and the bars show shares.
- **See every qubit** as an arrow in a ball. Up is 0 and down is 1. The arrow gets shorter when
  the qubit is entangled with others or disturbed by noise.
- **Change the conditions**: noise, readout error, shots and the simulation method.
- **Take the code.** The page shows a Python script that repeats the simulation.

The page handles up to 10 qubits and 400 gates. Python has no such limits.

## Options

```bash
ketforge web --port 9000 --no-browser
```

If the port is taken, the next free one is used, and the address is printed.

## How it works

The page is a single HTML file without outside dependencies. It sends the circuit to
`/api/run` as JSON. `web/api.py` checks it, runs the normal engines and returns the numbers;
the page does no physics itself. The server uses Python's standard library and listens on
`127.0.0.1` only, so other computers cannot reach it, and it refuses requests from other
websites. It is meant for one person at one computer. Do not put it on the internet as it is.
