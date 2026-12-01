#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Derived-quantity comparator for the C3D8I validation suite (autonomous lane).

The C3D8I cases need quantities that are not CSV columns: a beam curvature
recovered from nodal ``U1`` differences and the volumetric strain trace of the
element output.  This comparator reads the files the solver already writes and
owns the verdict; it declares no baseline.

Strict metric spec (unknown keys fail loudly)::

    {"name": "kappa_c3d8i", "kind": "curvature",
     "left":  {"top": [3, 4],  "bottom": [1, 2]},
     "right": {"top": [19, 20], "bottom": [17, 18]},
     "span": 8.0, "target": 1.0e-4, "rtol": 1.0e-3}

    curvature
        kind        "curvature"
        component   "u1" (default) | "u2" | "u3"
        left/right  {"top": [node...], "bottom": [node...]} — the two ends
        span        float, axial distance between the two ends
        target      float, analytic curvature
        rtol/atol   pass when |measured - target| <= atol + rtol*|target|;
                    requires ``target``
        min_rel_error
                    opposite direction for a negative control: pass only when
                    |measured - target|/|target| >= min_rel_error (used for the
                    same-mesh C3D8 case, whose bending stiffness must be far too
                    high).  ``target`` must be non-zero.
        measured    -((mean(u_top) - mean(u_bottom))_right -
                      (mean(u_top) - mean(u_bottom))_left) / span

    strain_trace
        kind        "strain_trace"
        atol        max |E11 + E22 + E33| over every integration point
        expect_points
                    optional int, integration points expected per element

Config example (the metric list is the only constructor parameter)::

    {
      "type": "c3d8i_derived",
      "actual": "implicit/element/c3d8i/c3d8i_bulk_mixed/c3d8i_bulk_mixed_elements.csv",
      "options": {
        "metrics": [
          {"name": "volume_trace", "kind": "strain_trace", "atol": 1e-9,
           "expect_points": 8}
        ]
      }
    }
"""

import csv
import math
from pathlib import Path

from symtest.file_comparator.base_comparator import BaseComparator, CompareContext
from symtest.file_comparator.result import ComparisonResult, Difference

_DISP_COMPONENTS = ("u1", "u2", "u3")
_CURVATURE_KEYS = {"name", "kind", "component", "left", "right", "span",
                   "target", "rtol", "atol", "min_rel_error"}
_TRACE_KEYS = {"name", "kind", "atol", "expect_points"}


class C3d8iDerivedComparator(BaseComparator):
    """Derived-quantity verdicts for the C3D8I small-strain validation suite."""

    comparator_type = "c3d8i_derived"

    def __init__(self, metrics):
        super().__init__()
        if not isinstance(metrics, list) or not metrics:
            raise TypeError("'metrics' must be a non-empty list")
        parsed = []
        for i, spec in enumerate(metrics):
            if not isinstance(spec, dict):
                raise TypeError(f"metric #{i} must be an object, got: {spec!r}")
            kind = spec.get("kind")
            if kind == "curvature":
                parsed.append(self._parse_curvature(i, spec))
            elif kind == "strain_trace":
                parsed.append(self._parse_trace(i, spec))
            else:
                raise ValueError(
                    f"metric #{i} kind must be 'curvature' or 'strain_trace', "
                    f"got: {kind!r}")
        names = [m["name"] for m in parsed]
        if len(names) != len(set(names)):
            raise ValueError("duplicate metric names; each metric needs a unique 'name'")
        # One compare spec carries one 'actual' file, so mixing a curvature
        # metric (displacement CSV) with a trace metric (element CSV) would
        # silently read the wrong columns. Use one spec per file instead.
        kinds = {m["kind"] for m in parsed}
        if len(kinds) > 1:
            raise ValueError(
                "metrics of different kinds need separate compare specs "
                f"(one 'actual' file per spec); got kinds: {sorted(kinds)}")
        self.metrics = parsed

    # ------------------------------------------------------------------
    # Spec validation
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_curvature(index, spec):
        unknown = sorted(set(spec) - _CURVATURE_KEYS)
        if unknown:
            raise ValueError(f"metric #{index} has unknown keys: {unknown}")
        missing = sorted({"name", "left", "right", "span", "target"} - set(spec))
        if missing:
            raise ValueError(f"metric #{index} is missing keys: {missing}")
        ends = {}
        for end in ("left", "right"):
            groups = spec[end]
            if not isinstance(groups, dict):
                raise TypeError(f"metric #{index} '{end}' must be an object")
            unknown = sorted(set(groups) - {"top", "bottom"})
            if unknown:
                raise ValueError(f"metric #{index} '{end}' has unknown keys: {unknown}")
            parsed_groups = {}
            for group in ("top", "bottom"):
                nodes = groups.get(group)
                if not isinstance(nodes, list) or not nodes:
                    raise ValueError(
                        f"metric #{index} '{end}.{group}' must be a non-empty node list")
                parsed_groups[group] = [int(node) for node in nodes]
            ends[end] = parsed_groups
        component = spec.get("component", "u1")
        if component not in _DISP_COMPONENTS:
            raise ValueError(
                f"metric #{index} component must be one of {_DISP_COMPONENTS}, "
                f"got: {component!r}")
        span = float(spec["span"])
        target = float(spec["target"])
        if not math.isfinite(span) or span <= 0.0:
            raise ValueError(f"metric #{index} 'span' must be positive, got: {span!r}")
        if not math.isfinite(target):
            raise ValueError(f"metric #{index} 'target' must be finite, got: {target!r}")
        min_rel_error = spec.get("min_rel_error")
        if min_rel_error is not None:
            min_rel_error = float(min_rel_error)
            if not math.isfinite(min_rel_error) or min_rel_error < 0.0:
                raise ValueError(
                    f"metric #{index} 'min_rel_error' must be non-negative, "
                    f"got: {min_rel_error!r}")
            if target == 0.0:
                raise ValueError(
                    f"metric #{index} uses 'min_rel_error' with target=0")
        return {
            "name": str(spec["name"]),
            "kind": "curvature",
            "component": component,
            "left": ends["left"],
            "right": ends["right"],
            "span": span,
            "target": target,
            "rtol": float(spec.get("rtol", 0.0)),
            "atol": float(spec.get("atol", 0.0)),
            "min_rel_error": min_rel_error,
        }

    @staticmethod
    def _parse_trace(index, spec):
        unknown = sorted(set(spec) - _TRACE_KEYS)
        if unknown:
            raise ValueError(f"metric #{index} has unknown keys: {unknown}")
        missing = sorted({"name", "atol"} - set(spec))
        if missing:
            raise ValueError(f"metric #{index} is missing keys: {missing}")
        atol = float(spec["atol"])
        if not math.isfinite(atol) or atol < 0.0:
            raise ValueError(f"metric #{index} 'atol' must be non-negative, got: {atol!r}")
        expect_points = spec.get("expect_points")
        if expect_points is not None:
            expect_points = int(expect_points)
            if expect_points <= 0:
                raise ValueError(
                    f"metric #{index} 'expect_points' must be positive, "
                    f"got: {expect_points!r}")
        return {
            "name": str(spec["name"]),
            "kind": "strain_trace",
            "atol": atol,
            "expect_points": expect_points,
        }

    # ------------------------------------------------------------------
    # CSV readers
    # ------------------------------------------------------------------
    @staticmethod
    def _require_actual(ctx, what):
        if not ctx.actual:
            raise ValueError(f"c3d8i_derived comparator requires 'actual' ({what})")
        path = Path(ctx.actual)
        if not path.is_file():
            raise ValueError(f"{what} not found: {path}")
        return path

    @classmethod
    def _read_disp(cls, ctx):
        path = cls._require_actual(ctx, "displacement CSV")
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fieldnames = reader.fieldnames or []
            missing = [c for c in ("node_label", *_DISP_COMPONENTS)
                       if c not in fieldnames]
            if missing:
                raise ValueError(f"displacement CSV {path} lacks columns: {missing}")
            by_node = {}
            for row in reader:
                by_node[str(row["node_label"]).strip()] = row
        if not by_node:
            raise ValueError(f"displacement CSV is empty: {path}")
        return by_node

    @classmethod
    def _read_strain(cls, ctx):
        path = cls._require_actual(ctx, "element CSV")
        header = ["variable", "component", "location", "instance",
                  "element_label", "node_label", "integration_point", "value"]
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            found = next(reader, None)
            if found != header:
                raise ValueError(f"Unexpected element CSV header: {path}")
            rows = [row for row in reader if row]
        if not rows:
            raise ValueError(f"element CSV is empty: {path}")
        return rows

    # ------------------------------------------------------------------
    # Metric evaluation
    # ------------------------------------------------------------------
    def _curvature(self, metric, by_node):
        def mean(group, end):
            values = []
            for node in metric[end][group]:
                row = by_node.get(str(node))
                if row is None:
                    raise ValueError(
                        f"node {node} ({end}.{group}) not found in displacement CSV")
                value = float(row[metric["component"]])
                if not math.isfinite(value):
                    raise ValueError(
                        f"node {node} {metric['component']} is not finite: {value!r}")
                values.append(value)
            return sum(values) / len(values)

        slope_left = mean("top", "left") - mean("bottom", "left")
        slope_right = mean("top", "right") - mean("bottom", "right")
        measured = -(slope_right - slope_left) / metric["span"]
        return measured

    def _evaluate_curvature(self, metric, by_node, stats, differences):
        name = metric["name"]
        measured = self._curvature(metric, by_node)
        target = metric["target"]
        rel_error = abs(measured - target) / abs(target) if target else math.inf
        stats[f"{name}.measured"] = measured
        stats[f"{name}.target"] = target
        stats[f"{name}.rel_error"] = rel_error

        if metric["min_rel_error"] is not None:
            limit = metric["min_rel_error"]
            stats[f"{name}.min_rel_error"] = limit
            if rel_error < limit:
                differences.append(Difference(
                    position=name,
                    expected=f"relative error >= {limit:.6g} (negative control)",
                    actual=f"{measured:.6g} (rel error {rel_error:.6g})",
                    diff_type="c3d8i_derived_failed"))
            return

        tol = metric["atol"] + metric["rtol"] * abs(target)
        stats[f"{name}.tolerance"] = tol
        if abs(measured - target) > tol:
            differences.append(Difference(
                position=name,
                expected=f"{target:.6g} +/- {tol:.3g}",
                actual=f"{measured:.6g}",
                diff_type="c3d8i_derived_failed"))

    def _evaluate_trace(self, metric, rows, stats, differences):
        name = metric["name"]
        components = {}
        for row in rows:
            if row[0] != "E":
                continue
            key = (row[4], row[6])
            components.setdefault(key, {})[row[1]] = float(row[7])
        if not components:
            differences.append(Difference(
                position=name,
                expected="strain rows in the element CSV",
                actual="no E rows found",
                diff_type="c3d8i_derived_failed"))
            return

        required = ("E11", "E22", "E33")
        per_element = {}
        max_trace = 0.0
        max_key = None
        for key, values in components.items():
            missing = [c for c in required if c not in values]
            if missing:
                differences.append(Difference(
                    position=f"{name} element {key[0]} ip {key[1]}",
                    expected=f"components {required}",
                    actual=f"missing {missing}",
                    diff_type="c3d8i_derived_failed"))
                continue
            trace = values["E11"] + values["E22"] + values["E33"]
            if not math.isfinite(trace):
                differences.append(Difference(
                    position=f"{name} element {key[0]} ip {key[1]}",
                    expected="finite trace",
                    actual=f"{trace!r}",
                    diff_type="c3d8i_derived_failed"))
                continue
            per_element.setdefault(key[0], set()).add(key[1])
            if abs(trace) > max_trace:
                max_trace, max_key = abs(trace), key
        stats[f"{name}.max_abs_trace"] = max_trace
        stats[f"{name}.integration_points"] = len(components)
        stats[f"{name}.tolerance"] = metric["atol"]
        if max_key is not None:
            stats[f"{name}.max_abs_trace_at"] = f"element {max_key[0]} ip {max_key[1]}"

        expect = metric["expect_points"]
        if expect is not None:
            for element, points in sorted(per_element.items()):
                if len(points) != expect:
                    differences.append(Difference(
                        position=f"{name} element {element}",
                        expected=f"{expect} integration points",
                        actual=str(len(points)),
                        diff_type="c3d8i_derived_failed"))

        if max_trace > metric["atol"]:
            differences.append(Difference(
                position=name,
                expected=f"max |tr eps| <= {metric['atol']:.3g}",
                actual=f"{max_trace:.6g} at element {max_key[0]} ip {max_key[1]}",
                diff_type="c3d8i_derived_failed"))

    # ------------------------------------------------------------------
    # Comparator entry point
    # ------------------------------------------------------------------
    def compare(self, ctx: CompareContext) -> ComparisonResult:
        result = ComparisonResult(
            file1=None,
            file2=str(ctx.actual) if ctx.actual else None)
        try:
            stats = {}
            differences = []
            disp_cache = None
            strain_cache = None
            for metric in self.metrics:
                if metric["kind"] == "curvature":
                    if disp_cache is None:
                        disp_cache = self._read_disp(ctx)
                    self._evaluate_curvature(metric, disp_cache, stats, differences)
                else:
                    if strain_cache is None:
                        strain_cache = self._read_strain(ctx)
                    self._evaluate_trace(metric, strain_cache, stats, differences)
            result.error_stats = stats
            result.differences = differences
            result.identical = not differences
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error in C3d8iDerivedComparator: %s", exc)
            result.error = str(exc)
            result.identical = False
        return result
