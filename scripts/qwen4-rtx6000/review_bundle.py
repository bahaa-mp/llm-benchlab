"""Package the rebuilt site for offline review and copy its five Markdown figures."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from check_site import check_site

FIGURES = (
    "01-capacity",
    "07b-speedup",
    "12-matched-validation",
    "request-latency-cdf",
    "capacity-tradeoffs",
)
SITE_FILES = (
    "index.html",
    "capacity.html",
    "article.md",
    "capacity.md",
    "article.css",
    "LICENSE",
    "REPORT-LICENSE.md",
    "assets/capacity-share.png",
    "assets/request-latencies.csv",
    "data/conditions.json",
    "data/points.csv",
    "data/original-measured-report.zip",
    *(f"assets/{stem}.{ext}" for stem in FIGURES for ext in ("png", "svg")),
)


def main():
    root = Path(__file__).resolve().parents[2]
    publication = root / "publication" / "qwen4-rtx6000"
    site = root / "dist" / "rebuilt-qwen4"
    review = publication / "review"
    review.mkdir(exist_ok=True)
    destination = review / "benchlab-reports.zip"

    with TemporaryDirectory(dir=review) as temp:
        stage = Path(temp) / "site"
        for name in SITE_FILES:
            source = (site / name).resolve()
            if not source.is_relative_to(site) or not source.is_file():
                raise ValueError(f"Missing report build product: {name}")
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
        # Check the exact files that will ship, even if dist contains other local files.
        check_site(stage)

        archive = Path(temp) / destination.name
        with ZipFile(archive, "w") as bundle:
            for name in SITE_FILES:
                compression = (
                    ZIP_STORED if name.endswith((".png", ".zip")) else ZIP_DEFLATED
                )
                # Fixed member timestamps keep a second packaging of this build identical.
                bundle.writestr(
                    ZipInfo(name),
                    (stage / name).read_bytes(),
                    compress_type=compression,
                )

        figures = publication / "assets"
        figures.mkdir(exist_ok=True)
        for stem in FIGURES:
            png = f"{stem}.png"
            (stage / "assets" / png).replace(figures / png)
        archive.replace(destination)

    print(f"Copied {len(FIGURES)} report figures to {figures}")
    print(f"Wrote the offline reports to {destination}")


if __name__ == "__main__":
    main()
