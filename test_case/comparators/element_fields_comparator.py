"""Compare long-form element CSVs with separate physical-field tolerances.

C3D8 validation retains S atol=0.01 and rtol=0.02, but uses E atol=1e-10.
The strain floor is below the loaded cases' strain scale (about 1e-6 to
1e-3) while accommodating near-zero roundoff. Identifiers and row counts
are checked exactly; the SymTest numeric core owns each channel verdict.

NLGEOM (large-deformation) cases carry S/LE/EVOL instead of S/E: LE is the
logarithmic strain and EVOL the current element volume. The strain channel
must be E (small strain) or LE (NLGEOM); tolerances stay per-channel in the
suite configuration (LG: atol_LE=1e-8, atol_EVOL=1e-8, rtol=2%).
"""

import csv

from symtest.file_comparator.extractor_comparator import ChannelData, ExtractorComparator


class ElementFieldsComparator(ExtractorComparator):
    comparator_type = "element_fields"

    def extract(self, ctx):
        def read(path):
            with open(path, encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                if header != ["variable", "component", "location", "instance",
                              "element_label", "node_label", "integration_point", "value"]:
                    raise ValueError(f"Unexpected element CSV header: {path}")
                rows = list(reader)
            if not rows or any(len(row) != len(header) for row in rows):
                raise ValueError(f"Empty or malformed element CSV: {path}")
            return rows

        expected, actual = read(ctx.baseline), read(ctx.actual)
        if len(expected) != len(actual):
            raise ValueError("Element CSV row counts differ")
        fields = {}
        for line, (ref, act) in enumerate(zip(expected, actual), 2):
            if ref[:-1] != act[:-1]:
                raise ValueError(f"Element CSV identifiers differ at line {line}")
            if ref[0] not in {"S", "E", "LE", "EVOL"}:
                raise ValueError(f"Unexpected element field: {ref[0]}")
            pair = fields.setdefault(ref[0], ([], []))
            pair[0].append(float(ref[-1]))
            pair[1].append(float(act[-1]))
        if "S" not in fields or not ({"E", "LE"} & fields.keys()):
            raise ValueError("Element CSV must contain S and E (small strain) "
                             "or S and LE (NLGEOM)")
        return {name: ChannelData(expected=ref, actual=act)
                for name, (ref, act) in fields.items()}
