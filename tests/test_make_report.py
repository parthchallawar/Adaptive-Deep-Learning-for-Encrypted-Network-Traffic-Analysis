"""``scripts/make_report.py`` and ``scripts/make_report_figures.py`` (plan phase 7, Part B).

The figures themselves need the real result files, so only the pure helpers are tested
here: the Markdown-table reader the figures rely on for phase-3 numbers, the
reproducibility table, and the Markdown -> HTML step of ``--pdf``.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib", reason="needs the `train` or `report` extra")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
figures = importlib.import_module("make_report_figures")
make_report = importlib.import_module("make_report")


def test_md_section_reads_the_table_under_its_heading(tmp_path: Path) -> None:
    md = tmp_path / "t.md"
    md.write_text(
        "# T\n\n## 3. Validation\n\nText.\n\n| Model | run group | AUC_K |\n|---|---|---|\n"
        "| A | `g-a` | 0.801 ± 0.002 |\n| B | `g-b` | 0.790 |\n\nAfter.\n\n"
        "## 4. Other\n\n| x |\n|---|\n| 1 |\n",
        encoding="utf-8",
    )
    rows = figures._md_section(md, "## 3.")
    assert [r["run group"] for r in rows] == ["`g-a`", "`g-b`"]
    assert figures._lead(rows[0]["AUC_K"]) == pytest.approx(0.801)
    assert figures._md_section(md, "## 4.") == [{"x": "1"}]


def test_lead_and_week_parse_table_cells() -> None:
    assert figures._lead("+6.1 [+5.9, +6.2]") == pytest.approx(6.1)
    assert figures._week("WEEK-2022-38") == 38
    with pytest.raises(ValueError):
        figures._week("no-number-here")


def test_reproducibility_lists_each_run_once_under_its_first_session(tmp_path: Path) -> None:
    def run(folder: str, name: str, commit: str) -> None:
        d = tmp_path / folder / "results" / name
        d.mkdir(parents=True)
        info = {"run_name": name, "seed": 0, "git_commit": commit, "git_dirty": False,
                "config_hash": "c" * 64, "libraries": {"torch": "2.10.0"},
                "hardware": "Linux; cpus=4; gpu=Tesla T4 x2"}
        (d / "run.json").write_text(json.dumps({"info": info, "status": "FINISHED"}))

    run("kaggle-p3-s1", "pt-x-s0", "a" * 40)
    run("kaggle-p3-s3", "pt-x-s0", "b" * 40)  # the same checkpoint mounted later
    run("kaggle-p3-s3", "ft-y-s0", "b" * 40)
    out = tmp_path / "repro.md"
    assert make_report.write_reproducibility(tmp_path, out) == 2
    text = out.read_text(encoding="utf-8")
    assert "| `pt-x-s0` | 0 | kaggle-p3-s1 (v14) | aaaaaaaaaaaa |" in text
    assert "kaggle-p3-s3 (v16) | bbbbbbbbbbbb" in text
    assert "gpu=Tesla T4 x2" in text


def test_markdown_to_html_makes_image_paths_absolute(tmp_path: Path) -> None:
    pytest.importorskip("markdown", reason="needs the `report` extra")
    (tmp_path / "fig.svg").write_text("<svg/>", encoding="utf-8")
    md = tmp_path / "doc.md"
    md.write_text("# Title\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![x](fig.svg)\n",
                  encoding="utf-8")
    html = make_report.markdown_to_html(md)
    assert "<title>Title</title>" in html
    assert "<table>" in html
    assert (tmp_path / "fig.svg").resolve().as_uri() in html
