"""
Demo launcher.

    uv run main.py            # list demos
    uv run main.py 4          # run demos/04_*.py
    uv run main.py 4 "Is Tokyo warmer than Paris?"   # extra args go to the demo
"""

import runpy
import sys
from pathlib import Path

DEMOS_DIR = Path(__file__).resolve().parent / "demos"


def list_demos() -> list[Path]:
    return sorted(p for p in DEMOS_DIR.glob("[0-9][0-9]_*.py"))


def main():
    demos = list_demos()
    if len(sys.argv) < 2:
        print("Available demos:\n")
        for p in demos:
            print(f"  {p.name[:2]}  {p.stem[3:].replace('_', ' ')}")
        print("\nRun one with:  uv run main.py <number> [args...]")
        return

    number = sys.argv[1].zfill(2)
    match = [p for p in demos if p.name.startswith(number + "_")]
    if not match:
        sys.exit(f"No demo numbered {number}. Run `uv run main.py` to list them.")

    script = match[0]
    sys.argv = [str(script), *sys.argv[2:]]   # demo sees its own args
    sys.path.insert(0, str(DEMOS_DIR))        # so the demo can import its helpers
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
