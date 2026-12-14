"""Build notebooks/03_camelbert_finetune.ipynb from its percent-format source.

The .py source stays plain, runnable Python (handy for review, diffs and a local smoke test).
Conventions in the source:
  # %%                 code cell
  # %% [markdown]      markdown cell (each line's leading "# " is stripped)
  # %% [embed-src]     replaced by one %%writefile cell per src/*.py module, so the
                       notebook carries the project's exact cleaning/eval/baseline code
  #! <cmd>             shell line: becomes "!<cmd>" in the notebook, a comment in the script

Run from the project root:  python scripts/build_notebook.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "03_camelbert_finetune.py"
# The committed notebooks/03_camelbert_finetune.ipynb is the executed Colab run (with outputs); a rebuild
# goes to build/ so it never overwrites it.
DST = ROOT / "build" / "03_camelbert_finetune.ipynb"
EMBED = ["__init__.py", "text.py", "data.py", "eda.py", "evaluate.py", "baseline.py"]

_MARK = re.compile(r"^# %%(?: \[(markdown|embed-src)\])?\s*$")


def _lines(text: str) -> list[str]:
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]] if lines else []


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(text)}


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def main() -> None:
    cells, kind, buf = [], None, []

    def flush():
        body = "\n".join(buf).strip("\n")
        if kind == "markdown":
            cells.append(markdown("\n".join(re.sub(r"^# ?", "", l) for l in body.split("\n"))))
        elif kind == "embed-src":
            cells.append(markdown("### Project code\nThe project's `src/` modules, written to disk so the rest of "
                                  "the notebook uses exactly the Step 1-2 cleaning, metrics and baseline."))
            src = "import os\nos.makedirs('src', exist_ok=True)\n"
            cells.append(code(src))
            for name in EMBED:
                content = (ROOT / "src" / name).read_text(encoding="utf-8")
                cells.append(code(f"%%writefile src/{name}\n{content}"))
        elif kind == "code" and body:
            cells.append(code(re.sub(r"^#! ", "!", body, flags=re.M)))

    for line in SRC.read_text(encoding="utf-8").split("\n"):
        m = _MARK.match(line)
        if m:
            if kind:
                flush()
            kind, buf = m.group(1) or "code", []
        else:
            buf.append(line)
    flush()

    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}}}
    DST.parent.mkdir(exist_ok=True)
    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {DST} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
