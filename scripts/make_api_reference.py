"""Write docs/api_reference.md from the docstrings.

    python scripts/make_api_reference.py
"""

import importlib
import inspect
from pathlib import Path

MODULES = [
    ("ketforge", "Top level"), ("ketforge.circuit", "Circuits"), ("ketforge.gates", "Gates"),
    ("ketforge.state", "States"), ("ketforge.observables", "Observables and entanglement"),
    ("ketforge.measurement", "Measurement"), ("ketforge.noise", "Noise"), ("ketforge.backends", "Backends"),
    ("ketforge.optimization", "Optimization"), ("ketforge.routing", "Routing"), ("ketforge.planner", "Planner"),
    ("ketforge.algorithms", "Algorithms"), ("ketforge.verification", "Verification"),
    ("ketforge.verification.propagation", "Exact noisy references"), ("ketforge.benchmarks", "Benchmark circuits"),
    ("ketforge.benchmarks.harness", "Benchmark harness"), ("ketforge.visualization", "Visualization"),
    ("ketforge.web", "Website"),
]


def summary(obj) -> str:
    text = inspect.getdoc(obj) or ""
    return " ".join(text.split("\n\n")[0].split())


def signature(obj) -> str:
    try:
        return str(inspect.signature(obj)).replace("'", "")
    except (TypeError, ValueError):
        return "(...)"


lines = ["# API reference", "", "Generated from the docstrings by `scripts/make_api_reference.py`. Use `help()` in Python",
         "for full descriptions.", ""]
seen = {}
for name, title in MODULES:
    module = importlib.import_module(name)
    names = getattr(module, "__all__", None) or [
        k for k, v in vars(module).items() if inspect.isfunction(v) and v.__module__ == name and not k.startswith("_")]
    lines += [f"## {title}: `{name}`", ""]
    if module.__doc__:
        lines += [" ".join(module.__doc__.strip().split("\n\n")[0].split()), ""]
    for item in names:
        obj = getattr(module, item)
        if inspect.ismodule(obj) or item == "__version__":
            continue
        if name != "ketforge" and id(obj) in seen and callable(obj):
            lines.append(f"- `{item}`: see [{seen[id(obj)]}](#{seen[id(obj)].lower().replace(' ', '-')})")
            continue
        if inspect.isclass(obj):
            if name == "ketforge":
                lines.append(f"- **`{item}`** (class): {summary(obj)}")
                continue
            lines.append(f"- **`{item}{signature(obj)}`**: {summary(obj)}")
            for member, value in vars(obj).items():
                if member.startswith("_") or inspect.isclass(value):
                    continue
                target = value.__func__ if isinstance(value, (classmethod, staticmethod)) else value
                if isinstance(value, property):
                    lines.append(f"  - `{member}`: {summary(value) or 'property'}")
                elif inspect.isfunction(target) and summary(target):
                    lines.append(f"  - `{member}{signature(target)}`: {summary(target)}")
        elif callable(obj):
            lines.append(f"- **`{item}{signature(obj)}`**: {summary(obj)}")
        else:
            lines.append(f"- `{item}`")
    lines.append("")
out = Path(__file__).parent.parent / "docs" / "api_reference.md"
out.write_text("\n".join(lines) + "\n")
print(f"{out}: {len(lines)} lines")
