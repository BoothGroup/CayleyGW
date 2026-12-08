"""The electron number and the total energy, and how they converge with the order.

The states below the chemical potential give the one-particle density matrix,
whose trace is the electron number, and ``calculate_total_energy`` adds the
Hartree-Fock functional of that density matrix to the Galitskii-Migdal
correlation energy.  One-shot G0W0 does not conserve the electron number, so
even the exact reference with every pole is not at the reference's count; the
finite orders converge to that reference, not to the integer.
"""

from __future__ import annotations

import numpy as np
from pyscf import gto, scf

from cayleygw import (
    CayleyGW,
    ExactG0W0SelfEnergy,
    UpfoldedDysonHamiltonian,
    calculate_total_energy,
    diagonalize_upfolded,
    enable_logging,
)

# --- controls ---------------------------------------------------------------
ATOM = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"  # geometry, Angstrom
BASIS = "cc-pvdz"  # orbital basis; no density fitting, so both routes share the exact interaction
ORDERS = (1, 3, 5, 7)  # conserved moment orders to measure against the exact reference
OMEGA_P = 1.0  # Cayley scale in Hartree
N_Q = "auto"  # contour nodes
VERBOSE = 1  # the log on standard error; 0 removes all but warnings, 2 adds progress counts

HARTREE_TO_EV = 27.211386245981


def main() -> None:
    enable_logging(VERBOSE)
    molecule = gto.M(atom=ATOM, basis=BASIS, unit="Angstrom", verbose=0)
    mean_field = scf.RHF(molecule)
    mean_field.kernel()

    # The reference: every self-energy pole, so only the one-shot approximation is left.
    exact = ExactG0W0SelfEnergy.from_mean_field(mean_field)
    exact_hamiltonian = UpfoldedDysonHamiltonian(
        np.diag(exact.reference.mo_energy),
        exact.hole,
        exact.particle,
        static_correction=exact.static_correction,
    )
    reference = calculate_total_energy(
        diagonalize_upfolded(exact_hamiltonian, verbose=VERBOSE),
        mean_field,
        # Exact sectors carry no Cayley map, so the chemical potential is given.
        chemical_potential=exact.reference.chemical_potential,
    )
    report = [
        f"mean-field energy           {mean_field.e_tot:16.8f} Ha",
        "exact G0W0, every pole:",
        f"  electron number           {reference.electron_number:16.8f}"
        f"   ({molecule.nelectron} in the reference)",
        f"  Hartree-Fock functional   {reference.hartree_fock:16.8f} Ha",
        f"  Galitskii-Migdal energy   {reference.galitskii_migdal:16.8f} Ha",
        f"  total energy              {reference.total:16.8f} Ha",
        "",
        "finite conserved order against the exact reference:",
        "  n   electron number   error in N    total energy [Ha]   error [meV]",
    ]

    for n_conserved in ORDERS:
        gw = CayleyGW(mean_field, omega_p=OMEGA_P, n_q=N_Q, verbose=VERBOSE)
        gw.kernel(n_conserved)
        # A realized spectrum knows its chemical potential: the center of its Cayley map.
        result = calculate_total_energy(gw.spectrum, mean_field)
        report.append(
            f"  {n_conserved}  {result.electron_number:16.8f}"
            f"  {result.electron_number - reference.electron_number:11.2e}"
            f"  {result.total:18.8f}"
            f"  {(result.total - reference.total) * HARTREE_TO_EV * 1e3:12.4f}"
        )

    print(
        f"\n{'=' * 78}\nResults: H2O/{BASIS} G0W0@RHF electron number and total energy\n{'=' * 78}"
    )
    print("\n".join(report))


if __name__ == "__main__":
    main()
