"""Build the article assets and downloadable report from the public measurement snapshot."""

import ast
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from benchlab.report import render_report


def value(cell):
    if not cell:
        return None
    try:
        return ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return cell


def main():
    scripts = Path(__file__).resolve().parent
    root = scripts.parents[1]
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/mpl"))
    from capacity_figure import build_capacity_figure
    from share_image import build_capacity_share_image

    publication = root / "publication/qwen4-rtx6000"
    example = root / "examples/rtx6000"
    output = root / "dist/rebuilt-qwen4"
    assets = output / "assets"
    data = output / "data"
    for directory in (assets, data):
        directory.mkdir(parents=True, exist_ok=True)
    # The Markdown in GitHub links to tracked evidence. Offline copies use the
    # same text with links to the files shipped alongside the rendered pages.
    site_links = {
        "../../examples/rtx6000/conditions.json": "data/conditions.json",
        "../../examples/rtx6000/points.csv": "data/points.csv",
        "../../examples/rtx6000/request-latencies.csv": "assets/request-latencies.csv",
        "review/benchlab-reports.zip": "data/original-measured-report.zip",
        "article.md": "index.html",
        "capacity.md": "capacity.html",
    }
    for name in ("article.md", "capacity.md"):
        markdown = (publication / name).read_text(encoding="utf-8")
        for repo_path, site_path in site_links.items():
            markdown = markdown.replace(f"]({repo_path})", f"]({site_path})")
        (output / name).write_text(markdown, encoding="utf-8")
    shutil.copyfile(publication / "article.css", output / "article.css")
    for name in ("LICENSE", "REPORT-LICENSE.md"):
        shutil.copyfile(root / name, output / name)
    for name in ("conditions.json", "points.csv"):
        shutil.copyfile(example / name, data / name)
    shutil.copyfile(example / "request-latencies.csv", assets / "request-latencies.csv")
    with (example / "points.csv").open(newline="") as f:
        rows = [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]
    build_capacity_figure(rows, assets)
    build_capacity_share_image(rows, assets)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        conditions = json.loads((example / "conditions.json").read_text())
        conditions.update(
            ended=max(r["end"] for r in rows), mtp_base=conditions["mtp_control"]
        )
        for name in ("conditions.json", "findings.md", "campaign-cost.json"):
            shutil.copyfile(example / name, work / name)
        figures = render_report(work, conditions, rows).parent
        for stem in ("01-capacity", "07b-speedup", "12-matched-validation"):
            for suffix in (".png", ".svg"):
                shutil.copyfile(figures / (stem + suffix), assets / (stem + suffix))
        for name in ("LICENSE", "REPORT-LICENSE.md"):
            shutil.copyfile(root / name, figures / name)
        shutil.make_archive(str(data / "original-measured-report"), "zip", figures)
    subprocess.run(
        [sys.executable, str(scripts / "request_cdf.py"), str(assets)], check=True
    )


if __name__ == "__main__":
    main()
