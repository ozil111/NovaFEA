"""Assertions for focused core regression cases."""
import argparse
import csv
import json
import math
from pathlib import Path


def check_roundtrip(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["load"]) == 1, data["load"]
    assert len(data["boundary"]) == 1, data["boundary"]
    assert data["load"][0]["nsid"] == 1
    assert data["boundary"][0]["nsid"] == 1
    assert data["nodeset"][0]["nids"] == [1], data["nodeset"]


def check_displacement(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8, len(rows)
    values = {int(row["node_label"]): tuple(float(row[key]) for key in ("u1", "u2", "u3")) for row in rows}
    for nid in (1, 2, 3, 4):
        assert math.isclose(values[nid][0], 0.1, rel_tol=1e-6, abs_tol=1e-8), values[nid]
    assert max(abs(u[1]) for u in values.values()) > 1e-5, values
    assert max(abs(u[2]) for u in values.values()) > 1e-5, values


def check_absent(paths: list[Path]) -> None:
    present = [str(path) for path in paths if path.exists()]
    assert not present, f"unexpected result files: {present}"


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    roundtrip = sub.add_parser("roundtrip")
    roundtrip.add_argument("path", type=Path)
    displacement = sub.add_parser("displacement")
    displacement.add_argument("path", type=Path)
    absent = sub.add_parser("absent")
    absent.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "roundtrip":
        check_roundtrip(args.path)
    elif args.command == "displacement":
        check_displacement(args.path)
    else:
        check_absent(args.paths)


if __name__ == "__main__":
    main()
