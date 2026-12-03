"""Remove all execution outputs from the retained legacy notebook before publication."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "notebooks/01_eda.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        cell["source"] = source.replace(
            "df.head(3)", 'df.dtypes.astype(str).value_counts().rename("column_count")'
        ).splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None
        cell["metadata"] = {}
    notebook["cells"][0]["source"] = [
        "# Legacy exploratory notebook (sanitized)\n",
        "\n",
        "Competition-era analysis only. Raw respondent outputs are intentionally removed.\n",
        "Install legacy and notebooks extras and obtain source data separately before running.\n",
        "The independent studies are documented under research/.\n",
    ]
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Removed execution outputs and replaced raw-row preview.")


if __name__ == "__main__":
    main()
