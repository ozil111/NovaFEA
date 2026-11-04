"""Focused acceptance checks for physical-field tolerance routing."""
import csv
import io
import unittest
from unittest.mock import patch
from pathlib import Path

from symtest.file_comparator.base_comparator import CompareContext
from symtest.file_comparator.factory import ComparatorFactory

WORKSPACE = Path(__file__).resolve().parents[1]
HEADER = ["variable", "component", "location", "instance", "element_label",
          "node_label", "integration_point", "value"]


class ElementFieldsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ComparatorFactory.set_plugin_dirs([str(WORKSPACE / 'comparators')])

    def compare(self, stress=100.005, strain=0.001, element="1", omit_strain=False):
        streams = []
        for s, e, label in [(100, 0.001, '1'), (stress, strain, element)]:
            stream = io.StringIO()
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerow(['S', 'S11', 'element', 'PART-1-1', label, '', '1', s])
            if not omit_strain:
                writer.writerow(['E', 'E11', 'element', 'PART-1-1', label, '', '1', e])
            stream.seek(0)
            streams.append(stream)
        comparator = ComparatorFactory.create_comparator(
            'element_fields', workspace=str(WORKSPACE), rtol=0.02, atol=0.01,
            channels={'S': {'atol': 0.01}, 'E': {'atol': 1e-10}})
        with patch('builtins.open', side_effect=streams):
            return comparator.compare(CompareContext(baseline='ref.csv', actual='act.csv'))

    def test_independent_tolerances(self):
        self.assertTrue(self.compare().identical)
        self.assertFalse(self.compare(strain=0).identical)
        self.assertFalse(self.compare(strain=0.0005).identical)
        self.assertFalse(self.compare(stress=110).identical)

    def test_identifiers_are_exact(self):
        self.assertFalse(self.compare(element='2').identical)

    def test_nonfinite_rejected(self):
        self.assertFalse(self.compare(strain=float('nan')).identical)

    def test_missing_strain_rejected(self):
        self.assertFalse(self.compare(omit_strain=True).identical)


if __name__ == '__main__':
    unittest.main()
