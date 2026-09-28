"""Assertions for the two general-contact benchmark cases.

Reads the solver contact diagnostics CSV (<prefix>_contact.csv) written by the
explicit solver when the model defines "contact" entities.

CSV columns:
    time, active_pairs, max_penetration,
    px, py, pz, ke,                       # system momentum / kinetic energy
    s0_fx, s0_fy, s0_fz, ...              # net contact force per surface
                                          # (surface i = i-th entry of "surfaces")
"""
import argparse
import csv
import math
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    assert path.exists(), f"contact diagnostics CSV not found: {path}"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows, f"contact diagnostics CSV is empty: {path}"
    return rows


def col(rows: list[dict], name: str) -> list[float]:
    return [float(row[name]) for row in rows]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def check_wall(path: Path) -> None:
    """Elastic block pressed onto a fixed rigid wall by a constant total force of 9000 N (-z)."""
    rows = load_rows(path)
    applied_total = 4000.0  # 4 top nodes x 1000 N
    max_penetration_limit = 0.05  # 10% of element size (0.5 m)

    active = col(rows, "active_pairs")
    assert max(active) >= 1, "contact never engaged (active_pairs == 0 in all rows)"

    penetrations = col(rows, "max_penetration")
    worst = max(penetrations)
    assert worst < max_penetration_limit, f"max penetration {worst:.6g} exceeds limit {max_penetration_limit}"

    # Steady-state window: second half of the analysis time.
    t = col(rows, "time")
    t_end = t[-1]
    steady = [row for row in rows if float(row["time"]) >= 0.5 * t_end]
    assert len(steady) >= 50, f"steady window too small: {len(steady)} rows"

    fz0 = col(steady, "s0_fz")  # net contact force on surface 0 (elastic block, pushed up +z)
    fz1 = col(steady, "s1_fz")  # net contact force on surface 1 (fixed wall)
    fx0 = col(steady, "s0_fx")
    fy0 = col(steady, "s0_fy")

    mean_fz0 = mean(fz0)
    assert 0.8 * applied_total <= mean_fz0 <= 1.2 * applied_total, (
        f"mean contact force on block {mean_fz0:.6g} N not balancing applied load {applied_total} N"
    )

    # Newton's third law: the per-surface sums must cancel globally.
    residual = mean([a + b for a, b in zip(fz0, fz1)])
    assert abs(residual) <= 1e-6 * abs(mean_fz0), (
        f"contact force self-balance violated: s0_fz + s1_fz = {residual:.6g}"
    )

    # Frictionless: tangential force must be negligible compared to the normal force.
    tangential = max(max(abs(v) for v in fx0), max(abs(v) for v in fy0))
    assert tangential <= 0.01 * abs(mean_fz0), (
        f"tangential force {tangential:.6g} too large for a frictionless contact"
    )


def check_impact(path: Path) -> None:
    """Two free blocks colliding after a short impulse; total momentum must be conserved."""
    rows = load_rows(path)
    max_penetration_limit = 0.05  # 5% of element size (1.0 m)

    active = col(rows, "active_pairs")
    assert max(active) >= 1, "contact never engaged (active_pairs == 0 in all rows)"

    penetrations = col(rows, "max_penetration")
    worst = max(penetrations)
    assert worst < max_penetration_limit, f"max penetration {worst:.6g} exceeds limit {max_penetration_limit}"

    t = col(rows, "time")
    pz = col(rows, "pz")
    px = col(rows, "px")
    py = col(rows, "py")

    # Impulse delivered: downward momentum present after the force ramp ends (t=0.021 s).
    flying = [p for tt, p in zip(t, pz) if 0.05 <= tt <= 0.2]
    assert flying, "no samples in the free-flight window"
    p_ref = mean(flying)
    assert p_ref < -100.0, f"expected downward momentum after impulse, got pz = {p_ref:.6g}"

    # Momentum conservation: no external force after t=0.021 s, so pz must stay
    # constant through the impact (internal contact forces cancel pairwise).
    window = [(tt, p) for tt, p in zip(t, pz) if tt > 0.05]
    assert len(window) >= 100, f"conservation window too small: {len(window)} rows"
    worst_dev = max(abs(p - p_ref) for _, p in window)
    assert worst_dev <= 1e-6 * abs(p_ref), (
        f"momentum not conserved: max |pz - p_ref| = {worst_dev:.6g} (p_ref = {p_ref:.6g})"
    )

    # No transverse momentum (frictionless, normal impact, no lateral forces).
    worst_px = max(abs(v) for v in px)
    worst_py = max(abs(v) for v in py)
    assert worst_px <= 1e-6 * abs(p_ref), f"spurious px momentum: {worst_px:.6g}"
    assert worst_py <= 1e-6 * abs(p_ref), f"spurious py momentum: {worst_py:.6g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    wall = sub.add_parser("wall", help="block pressed onto fixed wall benchmark")
    wall.add_argument("path", type=Path)
    impact = sub.add_parser("impact", help="two-block central impact benchmark")
    impact.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "wall":
        check_wall(args.path)
    else:
        check_impact(args.path)


if __name__ == "__main__":
    main()
