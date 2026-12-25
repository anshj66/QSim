"""Run the published benchmark set. Takes roughly half an hour on a two-core machine.

    python scripts/run_benchmarks.py benchmarks/results
"""

import json
import sys
from pathlib import Path

from ketforge.benchmarks.harness import default_specs, load_records, run_suite, summarize
from ketforge.benchmarks.noisy import SUITES

out = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results")
parts = sys.argv[2:] or ["ideal", "mqt", "noisy"]
engines = ["ketforge", "ketforge_fused", "ketforge_fused_single", "ketforge_numpy", "aer", "aer_single",
           "qulacs", "qsim", "cirq"]
say = lambda text: print(text, flush=True)

if "ideal" in parts:
    run_suite(default_specs((4, 8, 12, 16, 20, 22)), engines, output=out / "ideal", progress=say)
if "mqt" in parts:
    files = sorted(Path(__file__).parent.parent.joinpath("benchmarks/qasm").glob("mqt_*_20.qasm"))
    run_suite([{"qasm": str(f)} for f in files], engines, output=out / "mqt", progress=say)
if "noisy" in parts:
    (out / "noisy").mkdir(parents=True, exist_ok=True)
    for name, suite in SUITES.items():
        for r in suite():
            (out / "noisy" / f"{name}__{r['circuit']}__{r['engine']}.json").write_text(json.dumps(r, indent=1))
            say(f"{name:15s} {r['circuit']:20s} {r['engine']:9s} median {r['median_seconds']:.4f} s  "
                f"error {r['error']:.1e} (limit {r['tolerance']:.1e})  {'ok' if r['valid'] else 'INVALID'}")
for part in ("ideal", "mqt"):
    if (out / part).exists():
        say(f"\n{summarize(load_records(out / part))}")
