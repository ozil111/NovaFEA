#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""General-contact physics comparator (autonomous lane).

Reads the solver contact diagnostics CSV (<stem>_contact.csv) written by the
explicit solver when the model defines "contact" entities, and evaluates a
declarative list of physics checks declared in the compareSpec
``options.checks``.  No baseline file: the verdict is physics-based, not
golden-file based, so ``baseline`` is omitted from the spec.

CSV columns::

    time, active_pairs, max_penetration,
    px, py, pz, ke,            # system momentum / kinetic energy
    s0_fx, s0_fy, s0_fz, ...   # net contact force per surface
                               # (surface i = i-th entry of "surfaces")

The plugin owns the verdict: one structured ``Difference`` per violated
check, all observed values published through ``error_stats`` (prefixed with
the check name).

Check primitives (parameters are strict; unknown/misspelled keys fail loudly;
``name`` is always allowed to disambiguate error_stats keys):

  engaged       {min_pairs=1}
                contact engaged at least once: max(active_pairs) >= min_pairs
  penetration   {limit}
                max(max_penetration) < limit
  steady_mean   {column, target, rel_tol, window?, window_frac?, min_rows?,
                 per_row?}
                |mean(column) - target| <= rel_tol * |target| within window;
                per_row=true: every row in the window must individually
                satisfy |v - target| <= rel_tol * |target| (no averaging
                out of excursions)
  self_balance  {col_a, col_b, ref_column, rel_tol, window?, window_frac?, min_rows?}
                max|col_a + col_b| <= rel_tol * |mean(ref_column)| (per-row
                residual; residuals at different times must NOT cancel)
  negligible    {columns, ref_column, rel_tol, window?, window_frac?,
                 ref_window?, min_rows?}
                max|columns| <= rel_tol * |mean(ref_column)| (ref_window
                defaults to the value window; both default to all rows)
  threshold     {column, window, bound, sense=lt|gt, agg=mean|max|min|abs_max}
                aggregated column value strictly lt/gt bound within window
  conserved     {column, ref_window, check_window, rel_tol, min_rows?}
                max|column - ref_mean| <= rel_tol * |ref_mean| within
                check_window (ref_mean from ref_window, must be non-empty)

Windows: ``window``/``ref_window``/``check_window`` are ``[start, end]`` time
intervals in seconds; ``end`` may be null (up to the last sample).
``window_frac`` selects rows with ``t >= frac * t_end`` (steady-state style).
``min_rows`` guards against degenerate windows (verdict failure).

Config example (explicit/contact/test_cases.json)::

    {
      "type": "contact_physics",
      "actual": "explicit/contact/block_press_wall_contact.csv",
      "options": {
        "checks": [
          {"type": "engaged"},
          {"type": "penetration", "limit": 0.05},
          {"type": "steady_mean", "column": "s0_fz", "target": 4000.0,
           "rel_tol": 0.2, "window_frac": 0.5, "min_rows": 50}
        ]
      }
    }

Registration: type = "contact_physics" (declared via the explicit
``comparator_type`` class attribute).
"""

import csv
import math
from pathlib import Path

from symtest.file_comparator.base_comparator import BaseComparator, CompareContext
from symtest.file_comparator.result import ComparisonResult, Difference


class _CheckFailure(Exception):
    """A physics-check verdict failure (not a configuration error)."""

    def __init__(self, expected, actual, observed=None):
        super().__init__(f"expected {expected}, got {actual}")
        self.expected = expected
        self.actual = actual
        self.observed = observed or {}


def _params(spec, required, optional):
    """Validate one check spec strictly and return it (without 'type')."""
    allowed = {"name", *required, *optional}
    unknown = sorted(set(spec) - allowed - {"type"})
    if unknown:
        raise ValueError(
            f"unknown parameters {unknown} for check '{spec.get('type')}'; "
            f"supported: {sorted(allowed - {'name'})}")
    missing = sorted(k for k in required if k not in spec)
    if missing:
        raise ValueError(
            f"check '{spec.get('type')}' is missing parameters: {missing}")
    return {k: v for k, v in spec.items() if k != "type"}


def _column(rows, name):
    """Parse a CSV column to floats; missing columns are configuration errors.

    Non-finite values (NaN/inf) are rejected: they would silently pass
    tolerance comparisons (``abs(nan - x) > tol`` is False).
    """
    if name not in rows[0]:
        raise ValueError(
            f"column '{name}' not found in CSV; available: {sorted(rows[0])}")
    values = [float(row[name]) for row in rows]
    bad = sorted({row_index for row_index, value in enumerate(values)
                  if not math.isfinite(value)})
    if bad:
        raise ValueError(
            f"column '{name}' has non-finite value(s) (NaN/inf) at "
            f"CSV row(s) {[i + 2 for i in bad]}")
    return values


def _times(rows):
    return _column(rows, "time")


def _interval(value, key):
    """Parse a [start, end] time interval; end may be None (to last sample)."""
    if (not isinstance(value, (list, tuple)) or len(value) != 2):
        raise ValueError(f"'{key}' must be a [start, end] pair, got: {value!r}")
    start, end = value
    return float(start), (None if end is None else float(end))


def _select(rows, spec, key="window", frac_key="window_frac"):
    """Select rows by absolute interval, steady-state fraction, or all rows."""
    times = _times(rows)
    if spec.get(key) is not None:
        start, end = _interval(spec[key], key)
        picked = [row for row, t in zip(rows, times)
                  if t >= start and (end is None or t <= end)]
    elif spec.get(frac_key) is not None:
        frac = float(spec[frac_key])
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"'{frac_key}' must be within [0, 1], got {frac}")
        picked = [row for row, t in zip(rows, times) if t >= frac * times[-1]]
    else:
        picked = list(rows)
    min_rows = int(spec.get("min_rows", 0))
    if len(picked) < max(min_rows, 1):
        raise _CheckFailure(
            f">= {max(min_rows, 1)} rows in window", f"{len(picked)} rows")
    return picked


def _mean(values):
    return sum(values) / len(values)


def _fmt(value):
    return f"{value:.6g}"


# ----------------------------------------------------------------------
# Check primitives: (rows, spec) -> (observed stats, failure | None)
# ----------------------------------------------------------------------

def _check_engaged(rows, spec):
    spec = _params(spec, required=(), optional=("min_pairs",))
    min_pairs = float(spec.get("min_pairs", 1))
    worst = max(_column(rows, "active_pairs"))
    observed = {"max_active_pairs": worst}
    if worst < min_pairs:
        raise _CheckFailure(f">= {min_pairs:g} active pairs",
                            _fmt(worst), observed)
    return observed, None


def _check_penetration(rows, spec):
    spec = _params(spec, required=("limit",), optional=())
    limit = float(spec["limit"])
    worst = max(_column(rows, "max_penetration"))
    observed = {"max_penetration": worst}
    if not worst < limit:
        raise _CheckFailure(f"< {limit:g}", _fmt(worst), observed)
    return observed, None


def _check_steady_mean(rows, spec):
    spec = _params(spec, required=("column", "target", "rel_tol"),
                   optional=("window", "window_frac", "min_rows", "per_row"))
    picked = _select(rows, spec)
    target = float(spec["target"])
    rel_tol = float(spec["rel_tol"])
    values = _column(picked, spec["column"])
    if spec.get("per_row"):
        # Every row must individually hit the target: excursions at
        # individual samples cannot be averaged away.
        worst = max(abs(v - target) for v in values)
        observed = {"max_abs_err": worst, "rows": len(picked)}
        if worst > rel_tol * abs(target):
            raise _CheckFailure(
                f"|v - {_fmt(target)}| <= {_fmt(rel_tol)} * |target| per row",
                _fmt(worst), observed)
        return observed, None
    value = _mean(values)
    observed = {f"mean({spec['column']})": value, "rows": len(picked)}
    if abs(value - target) > rel_tol * abs(target):
        raise _CheckFailure(
            f"{_fmt(target * (1 - rel_tol))} <= mean <= {_fmt(target * (1 + rel_tol))}",
            _fmt(value), observed)
    return observed, None


def _check_self_balance(rows, spec):
    spec = _params(spec, required=("col_a", "col_b", "ref_column", "rel_tol"),
                   optional=("window", "window_frac", "min_rows"))
    picked = _select(rows, spec)
    # Per-row residual (max over rows): residual at one time must not be
    # cancelled by the residual at another time.
    residual = max(abs(a + b) for a, b in zip(_column(picked, spec["col_a"]),
                                              _column(picked, spec["col_b"])))
    ref = _mean(_column(picked, spec["ref_column"]))
    rel_tol = float(spec["rel_tol"])
    observed = {"max_residual": residual, f"mean({spec['ref_column']})": ref,
                "rows": len(picked)}
    if residual > rel_tol * abs(ref):
        raise _CheckFailure(
            f"max|{spec['col_a']} + {spec['col_b']}| <= "
            f"{_fmt(rel_tol)} * |{ref:.6g}| (per row)",
            _fmt(residual), observed)
    return observed, None


def _check_negligible(rows, spec):
    spec = _params(spec, required=("columns", "ref_column", "rel_tol"),
                   optional=("window", "window_frac", "ref_window", "min_rows"))
    columns = spec["columns"]
    if not isinstance(columns, list) or not columns:
        raise ValueError("'columns' must be a non-empty list of column names")
    picked = _select(rows, spec)
    if spec.get("ref_window") is not None:
        ref_rows = _select(rows, {"window": spec["ref_window"]})
    else:
        ref_rows = picked
    worst = max(max(abs(v) for v in _column(picked, name)) for name in columns)
    ref = _mean(_column(ref_rows, spec["ref_column"]))
    rel_tol = float(spec["rel_tol"])
    observed = {"max_abs": worst, f"mean({spec['ref_column']})": ref,
                "rows": len(picked)}
    if worst > rel_tol * abs(ref):
        raise _CheckFailure(
            f"max|{'|, |'.join(columns)}| <= {_fmt(rel_tol)} * |{ref:.6g}|",
            _fmt(worst), observed)
    return observed, None


def _check_threshold(rows, spec):
    spec = _params(spec, required=("column", "window", "bound"),
                   optional=("sense", "agg"))
    picked = _select(rows, spec)
    column = spec["column"]
    values = _column(picked, column)
    agg = spec.get("agg", "mean")
    if agg == "mean":
        value = _mean(values)
    elif agg == "max":
        value = max(values)
    elif agg == "min":
        value = min(values)
    elif agg == "abs_max":
        value = max(abs(v) for v in values)
    else:
        raise ValueError(f"unsupported agg '{agg}' (mean|max|min|abs_max)")
    bound = float(spec["bound"])
    sense = spec.get("sense", "lt")
    observed = {f"{agg}({column})": value, "rows": len(picked)}
    if (sense == "lt" and not value < bound) or (sense == "gt" and not value > bound):
        raise _CheckFailure(f"{agg} {sense} {bound:g}",
                            _fmt(value), observed)
    return observed, None


def _check_conserved(rows, spec):
    spec = _params(spec, required=("column", "ref_window", "check_window", "rel_tol"),
                   optional=("min_rows",))
    column = spec["column"]
    ref_rows = _select(rows, {"window": spec["ref_window"]})
    picked = _select(rows, {"window": spec["check_window"],
                            "min_rows": spec.get("min_rows", 0)})
    ref = _mean(_column(ref_rows, column))
    worst = max(abs(v - ref) for v in _column(picked, column))
    rel_tol = float(spec["rel_tol"])
    observed = {f"mean({column})": ref, "max_deviation": worst,
                "rows": len(picked)}
    if worst > rel_tol * abs(ref):
        raise _CheckFailure(
            f"max|{column} - ref| <= {_fmt(rel_tol)} * |{ref:.6g}|",
            _fmt(worst), observed)
    return observed, None


_CHECKS = {
    "engaged": _check_engaged,
    "penetration": _check_penetration,
    "steady_mean": _check_steady_mean,
    "self_balance": _check_self_balance,
    "negligible": _check_negligible,
    "threshold": _check_threshold,
    "conserved": _check_conserved,
}


class ContactPhysicsComparator(BaseComparator):
    """Autonomous-lane comparator evaluating contact physics check lists.

    Config keys (declared under the compareSpec ``options`` namespace)::

        checks  required; non-empty list of check specs (see module docstring)
    """

    comparator_type = "contact_physics"

    def __init__(self, checks):
        super().__init__()
        if not isinstance(checks, list) or not checks:
            raise TypeError(
                "'checks' must be a non-empty list of check specifications")
        self.checks = checks

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _load_rows(actual):
        if not actual:
            raise ValueError(
                "contact_physics comparator requires 'actual' to point at a "
                "contact diagnostics CSV")
        path = Path(actual)
        if not path.is_file():
            raise ValueError(f"contact diagnostics CSV not found: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"contact diagnostics CSV is empty: {path}")
        return rows

    # ------------------------------------------------------------------
    # Core comparison
    # ------------------------------------------------------------------
    def compare(self, ctx: CompareContext) -> ComparisonResult:
        result = ComparisonResult(
            file1=None,
            file2=str(ctx.actual) if ctx.actual else None)
        try:
            rows = self._load_rows(ctx.actual)
            stats = {}
            differences = []
            seen = set()
            for spec in self.checks:
                if not isinstance(spec, dict) or "type" not in spec:
                    raise ValueError(
                        f"each check must be an object with a 'type' key, "
                        f"got: {spec!r}")
                handler = _CHECKS.get(spec["type"])
                if handler is None:
                    raise ValueError(
                        f"unknown check type '{spec['type']}'; "
                        f"supported: {sorted(_CHECKS)}")
                name = str(spec.get("name") or spec["type"])
                if name in seen:
                    raise ValueError(
                        f"duplicate check name '{name}' "
                        f"(set 'name' to disambiguate)")
                seen.add(name)
                try:
                    observed, failure = handler(rows, spec)
                except _CheckFailure as exc:
                    observed, failure = exc.observed, (exc.expected, exc.actual)
                for key, value in observed.items():
                    stats[f"{name}.{key}"] = value
                if failure is not None:
                    differences.append(Difference(
                        position=name, expected=failure[0],
                        actual=failure[1], diff_type="physics_check_failed"))
            result.error_stats = stats
            result.differences = differences
            result.identical = not differences
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error in ContactPhysicsComparator: %s", exc)
            result.error = str(exc)
            result.identical = False
        return result
