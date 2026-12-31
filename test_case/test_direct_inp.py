"""Direct INP CLI smoke tests. Run after a Release build."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CASES = Path(__file__).resolve().parent
APP = CASES.parent / "bin" / "Release" / ("NovaFEA_app.exe" if os.name == "nt" else "NovaFEA_app")
BEAM = "implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp"
EXPLICIT = "explicit/element/tet4/legacy/tet4_mat1_ex.inp"


class DirectInpTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.deck = self.root / "model dir" / "example.inp"
        self.deck.parent.mkdir()
        self.vtk = self.deck.with_suffix(".vtk")

    def solve(self, *args, success=True):
        result = subprocess.run([APP, "-i", self.deck, *args], cwd=self.root,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=45, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode == 0, success, result.stdout)
        return result.stdout

    def test_default_beam(self):
        shutil.copyfile(CASES / BEAM, self.deck)
        self.solve()
        text = self.vtk.read_text()
        self.assertIn("VECTORS Displacement ", text)
        self.assertNotIn("VECTORS Velocity ", text)
        self.assertNotIn("VECTORS Acceleration ", text)
        for field in ("S11", "E12", "VonMises", "EVOL", "E23_IP8"):
            self.assertIn(f"SCALARS {field} ", text)
        self.assertFalse(list(self.root.rglob("*.json*")))
        self.assertFalse(list(self.root.rglob("*.vtu")))

    def test_quadratic_fields_match_csv(self):
        for case, ip, strain in [("tet10/t01_fx", 4, "E"), ("hex20/t01_uniaxial_lg", 27, "LE")]:
            with self.subTest(case=case):
                folder = CASES / "implicit/element" / case
                shutil.copyfile(folder / (folder.name + ".inp"), self.deck)
                self.solve("-o", "result.vtk", "--output-csv", "result")
                self.assertFalse(self.vtk.exists())
                lines = (self.root / "result.vtk").read_text().splitlines()
                with (self.root / "result_elements.csv").open() as f:
                    rows = list(csv.DictReader(f))
                for component in ("S11", strain + "11"):
                    index = lines.index(f"SCALARS {component}_IP{ip} float 1")
                    row = next(r for r in rows if r["component"] == component
                               and int(r["integration_point"]) == ip)
                    expected = float(row["value"])
                    self.assertNotEqual(expected, 0)
                    self.assertAlmostEqual(float(lines[index+2]), expected, delta=abs(expected)*1e-7)

    def test_explicit(self):
        self.deck.write_bytes((CASES / EXPLICIT).read_bytes().replace(b"nlgeom=YES", b"nlgeom=NO"))
        self.solve()
        lines = self.vtk.read_text().splitlines()
        for field in ("Displacement", "Velocity", "Acceleration"):
            start = lines.index(f"VECTORS {field} float") + 1
            self.assertTrue(any(float(v) for line in lines[start:start+4] for v in line.split()))

    def test_explicit_nlgeom_rejected(self):
        shutil.copyfile(CASES / EXPLICIT, self.deck)
        self.assertIn("NLGEOM=YES", self.solve(success=False))
        self.assertFalse(self.vtk.exists())

    def test_automatic_explicit_rejected(self):
        self.deck.write_bytes((CASES / EXPLICIT).read_bytes().replace(b", direct user control", b""))
        self.assertIn("DIRECT USER CONTROL", self.solve(success=False))
        self.assertFalse(self.vtk.exists())

    def test_no_implicit_snapshot(self):
        shutil.copyfile(CASES / BEAM, self.deck)
        self.solve("--explain")
        self.solve("--output-csv", "beam")
        self.assertTrue((self.root / "beam_disp.csv").exists())
        self.assertFalse(self.vtk.exists())


if __name__ == "__main__":
    unittest.main()
