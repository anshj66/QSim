"""The documentation must run and its links must resolve."""

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


@pytest.mark.parametrize("page", ["README.md", "docs/quickstart.md"])
def test_python_blocks_run(page):
    namespace: dict = {}
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(), re.S)
    assert blocks
    for block in blocks:  # later blocks may use names from earlier ones
        exec(compile(block, page, "exec"), namespace)


def test_command_line_blocks_run(tmp_path):
    from ketforge.cli.main import main

    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        for page in ("README.md", "docs/quickstart.md"):
            for block in re.findall(r"```bash\n(.*?)```", (ROOT / page).read_text(), re.S):
                for line in block.splitlines():
                    line = line.split("  #")[0].strip()
                    if line.startswith("ketforge ") and not line.startswith(("ketforge bench", "ketforge verify", "ketforge web")):
                        import shlex

                        assert main(shlex.split(line)[1:]) == 0, line
    finally:
        os.chdir(here)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_resolve(page):
    for target in re.findall(r"\]\(([^)#]+?)(?:#[^)]*)?\)", page.read_text()):
        if not target.startswith("http"):
            assert (page.parent / target).exists(), f"{page.name} links to {target}"
