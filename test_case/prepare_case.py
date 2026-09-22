"""Remove declared generated files so old output cannot satisfy a new run."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    workspace = Path.cwd().resolve()
    for name in args.paths:
        path = (workspace / name).resolve()
        if not path.is_relative_to(workspace) or "baselines" in path.parts or "benchmark" in path.parts:
            parser.error(f"Not a generated output in the workspace: {name}")
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
