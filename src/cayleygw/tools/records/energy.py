"""Record of :mod:`cayleygw.tools.energy`: the electron number and the total energy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TotalEnergyResult:
    """Electron number and total energy of a Dyson spectrum, with the energy's two parts.

    Attributes:
        chemical_potential: Energy in Hartree between removal and addition poles.
        electron_number: Trace of the spin-summed density matrix, plus two for every
            frozen orbital.
        hartree_fock: Hartree-Fock functional of that density matrix in Hartree, with
            the nuclear repulsion.
        galitskii_migdal: Galitskii-Migdal correlation energy in Hartree.
    """

    chemical_potential: float
    electron_number: float
    hartree_fock: float
    galitskii_migdal: float

    @property
    def total(self) -> float:
        """Total energy in Hartree: the Hartree-Fock functional plus the correlation energy."""

        return self.hartree_fock + self.galitskii_migdal
