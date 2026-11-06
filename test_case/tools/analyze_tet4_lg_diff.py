"""Compare constitutive candidates at measured Tet4 benchmark deformations.

This is an algorithm probe, not a replacement solver or an Abaqus implementation.
Run with the NovaFEA Python environment; requires numpy.
"""
import numpy as np


def candidates(f, young=21e6, poisson=0.3):
    identity = np.eye(3)
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))

    def elastic(e):
        return lam * np.trace(e) * identity + 2 * mu * e

    green = (f.T @ f - identity) / 2
    svk = f @ elastic(green) @ f.T / np.linalg.det(f)
    values, vectors = np.linalg.eigh(f @ f.T)
    le = (vectors * (0.5 * np.log(values))) @ vectors.T
    # One increment from a stress-free identity configuration. With old stress
    # zero, the HW rotation of old stress contributes zero.
    h = 2 * (f - identity) @ np.linalg.inv(f + identity)
    hw = elastic((h + h.T) / 2)
    return {"SVK": svk, "C:LE": elastic(le), "HW one increment": hw}


if __name__ == "__main__":
    np.set_printoptions(precision=12, suppress=True)
    shear = np.eye(3)
    shear[0, 2] = 6000 / (21e6 / 2.6)
    symmetric = np.eye(3)
    symmetric[0, 2] = symmetric[2, 0] = 0.0005
    for name, f in (("t01_fx_lg (ideal equilibrium)", shear),
                    ("t02_e13_lg (prescribed F)", symmetric)):
        print(name)
        for model, stress in candidates(f).items():
            print(f"  {model}: S11,S22,S33,S13 = "
                  f"{stress[[0, 1, 2, 0], [0, 1, 2, 2]]}")
