"""Install a built wheel and exercise its presets from an empty working directory."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifact", type=Path, help="A wheel or a directory containing one wheel"
    )
    args = parser.parse_args()
    wheel = args.artifact.resolve()
    if wheel.is_dir():
        wheels = list(wheel.glob("*.whl"))
        if len(wheels) != 1:
            parser.error(
                "Pass an explicit wheel when the directory does not contain exactly one."
            )
        wheel = wheels[0]
    if not wheel.is_file() or wheel.suffix != ".whl":
        parser.error(f"Wheel not found: {wheel}")

    # Keep the (potentially large) test installation on the build artifact volume.
    with TemporaryDirectory(dir=wheel.parent) as install, TemporaryDirectory() as work:
        venv = Path(install) / "venv"
        subprocess.run(["uv", "venv", "--python", sys.executable, venv], check=True)
        if os.name == "nt":
            python, bench = venv / "Scripts/python.exe", venv / "Scripts/bench.exe"
        else:
            python, bench = venv / "bin/python", venv / "bin/bench"
        subprocess.run(["uv", "pip", "install", "--python", python, wheel], check=True)

        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for options, launches, primary in [
            ([], {"A", "B", "C", "L"}, [1024, 256]),
            (["--pack", "smoke"], {"A"}, [128, 128]),
        ]:
            output = subprocess.check_output(
                [bench, "plan", *options], cwd=work, env=env, text=True
            )
            plan = json.loads(output)
            if (
                set(plan["launches"]) != launches
                or plan["profiles"]["primary"][0] != primary
            ):
                raise ValueError(
                    f"Unexpected installed presets for bench plan {options!r}"
                )
    print("Installed wheel passed the default and smoke-pack plans.")


if __name__ == "__main__":
    main()
