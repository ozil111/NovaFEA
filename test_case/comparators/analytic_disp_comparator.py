#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analytic displacement comparator (autonomous lane).

Reads the solver displacement CSV (<prefix>_disp.csv, columns
``instance,node_label,u1,u2,u3,mag``) and checks per-node displacement
components against hand-derived analytic targets declared in the compareSpec
``options.targets``.  No baseline file: the verdict is physics/analytic based.

Target spec fields (strict; unknown keys fail loudly)::

    node       required int    user node id (node_label column)
    component  required str    "u1" | "u2" | "u3" | "mag"
    target     required float  analytic target value
    rtol       optional float  relative tolerance (default 0.0)
    atol       optional float  absolute tolerance (default 0.0)
    name       optional str    disambiguates error_stats keys

Acceptance: |value - target| <= atol + rtol * |target|.

Config example::

    {
      "type": "analytic_disp",
      "actual": "case/case_disp.csv",
      "options": {
        "targets": [
          {"node": 5,  "component": "u3", "target": 0.036, "rtol": 0.02},
          {"node": 15, "component": "u1", "target": 0.0,   "atol": 1e-8}
        ]
      }
    }
"""

import csv
import math
from pathlib import Path

from symtest.file_comparator.base_comparator import BaseComparator, CompareContext
from symtest.file_comparator.result import ComparisonResult, Difference

_COMPONENTS = ("u1", "u2", "u3", "mag")


class AnalyticDispComparator(BaseComparator):
    """Autonomous-lane comparator for analytic displacement targets."""

    comparator_type = "analytic_disp"

    def __init__(self, targets):
        super().__init__()
        if not isinstance(targets, list) or not targets:
            raise TypeError("'targets' must be a non-empty list")
        parsed = []
        for i, spec in enumerate(targets):
            if not isinstance(spec, dict):
                raise TypeError(f"target #{i} must be an object, got: {spec!r}")
            unknown = sorted(set(spec) - {"node", "component", "target",
                                          "rtol", "atol", "name"})
            if unknown:
                raise ValueError(f"target #{i} has unknown keys: {unknown}")
            missing = sorted({"node", "component", "target"} - set(spec))
            if missing:
                raise ValueError(f"target #{i} is missing keys: {missing}")
            component = spec["component"]
            if component not in _COMPONENTS:
                raise ValueError(
                    f"target #{i} component must be one of {_COMPONENTS}, "
                    f"got: {component!r}")
            parsed.append({
                "node": int(spec["node"]),
                "component": component,
                "target": float(spec["target"]),
                "rtol": float(spec.get("rtol", 0.0)),
                "atol": float(spec.get("atol", 0.0)),
                "name": str(spec.get("name") or
                            f"node{spec['node']}_{component}"),
            })
            if not math.isfinite(parsed[-1]["target"]):
                raise ValueError(
                    f"target #{i} must be finite, got: {spec['target']!r}")
        names = [t["name"] for t in parsed]
        if len(names) != len(set(names)):
            raise ValueError("duplicate target names; use 'name' to disambiguate")
        self.targets = parsed

    @staticmethod
    def _load_rows(actual):
        if not actual:
            raise ValueError(
                "analytic_disp comparator requires 'actual' to point at a "
                "displacement CSV")
        path = Path(actual)
        if not path.is_file():
            raise ValueError(f"displacement CSV not found: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"displacement CSV is empty: {path}")
        return rows

    def compare(self, ctx: CompareContext) -> ComparisonResult:
        result = ComparisonResult(
            file1=None,
            file2=str(ctx.actual) if ctx.actual else None)
        try:
            rows = self._load_rows(ctx.actual)
            by_node = {}
            for row in rows:
                by_node.setdefault(str(row["node_label"]), row)

            stats = {}
            differences = []
            for target in self.targets:
                name = target["name"]
                row = by_node.get(str(target["node"]))
                if row is None:
                    differences.append(Difference(
                        position=name,
                        expected=f"node {target['node']} present",
                        actual="node not found in CSV",
                        diff_type="analytic_disp_failed"))
                    continue
                value = float(row[target["component"]])
                tol = target["atol"] + target["rtol"] * abs(target["target"])
                stats[f"{name}.value"] = value
                stats[f"{name}.target"] = target["target"]
                stats[f"{name}.tolerance"] = tol
                # NaN/inf would silently pass the tolerance comparison below
                if not math.isfinite(value):
                    differences.append(Difference(
                        position=name,
                        expected=f"finite value, "
                                 f"{target['target']:.6g} +/- {tol:.3g}",
                        actual=f"{value!r}",
                        diff_type="analytic_disp_failed"))
                elif abs(value - target["target"]) > tol:
                    differences.append(Difference(
                        position=name,
                        expected=f"{target['target']:.6g} +/- {tol:.3g}",
                        actual=f"{value:.6g}",
                        diff_type="analytic_disp_failed"))
            result.error_stats = stats
            result.differences = differences
            result.identical = not differences
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error in AnalyticDispComparator: %s", exc)
            result.error = str(exc)
            result.identical = False
        return result
