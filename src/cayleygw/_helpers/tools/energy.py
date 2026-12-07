"""Private helpers of :mod:`cayleygw.tools.energy`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .. import tolerances as limits
from ..errors import ValidationError
from ..validate import ComplexArray, FloatArray, _check
from .spectrum import _chemical_potential_from_problem

if TYPE_CHECKING:
    from ...tools.records.upfold import DysonSpectrum


def _resolved_chemical_potential(spectrum: DysonSpectrum, chemical_potential: Any) -> float:
    """Return the given chemical potential, or the Cayley-map center of the realization."""

    if chemical_potential is None:
        return _chemical_potential_from_problem(spectrum.problem)
    return _check.finite_real(chemical_potential, "chemical_potential")


def _occupied_dyson_orbitals(
    spectrum: DysonSpectrum, chemical_potential: float
) -> tuple[FloatArray, ComplexArray]:
    """Return the energies and Dyson orbitals of the states below the chemical potential."""

    occupied = np.asarray(spectrum.energies) < chemical_potential
    orbitals = np.asarray(spectrum.eigenvectors)[spectrum.problem.physical_slice][:, occupied]
    return np.asarray(spectrum.energies)[occupied], orbitals


def _hartree_fock_energy(
    mean_field: Any, density: ComplexArray, mo_indices: tuple[int, ...] | None
) -> tuple[float, int]:
    """Return the Hartree-Fock functional of a physical density matrix and the frozen count.

    The density matrix is embedded in the mean field's orbitals with every
    occupied orbital outside ``mo_indices`` doubly occupied, and the Coulomb
    and exchange matrices are rebuilt from it. The energy includes the nuclear
    repulsion.
    """

    coefficients = np.asarray(mean_field.mo_coeff, dtype=np.float64)
    occupations = np.asarray(mean_field.mo_occ, dtype=np.float64)
    if coefficients.ndim != 2 or occupations.shape != (coefficients.shape[1],):
        raise ValidationError("mean_field must be a restricted PySCF mean field")
    nmo = coefficients.shape[1]
    indices = np.arange(nmo) if mo_indices is None else np.asarray(mo_indices, dtype=np.int64)
    if indices.size != density.shape[0] or (indices.size and int(indices.max()) >= nmo):
        raise ValidationError("the spectrum's physical orbitals are not orbitals of mean_field")
    frozen = np.ones(nmo, dtype=bool)
    frozen[indices] = False
    if np.any(np.abs(occupations[frozen] - 2.0) > limits.REFERENCE_TOLERANCE):
        raise ValidationError("an orbital outside the spectrum must be doubly occupied")
    full = np.zeros((nmo, nmo), dtype=np.complex128)
    full[np.ix_(indices, indices)] = density
    full[frozen, frozen] = 2.0
    density_ao = coefficients @ full @ coefficients.T
    if float(np.max(np.abs(density_ao.imag))) > limits.RELATIVE_TOLERANCE:
        raise ValidationError("the density matrix is not real in the atomic-orbital basis")
    density_ao = np.ascontiguousarray(density_ao.real)
    core = np.asarray(mean_field.get_hcore())
    coulomb, exchange = mean_field.get_jk(mean_field.mol, density_ao)
    fock = core + coulomb - 0.5 * exchange
    electronic = 0.5 * float(np.einsum("ij,ji->", density_ao, core + fock))
    return electronic + float(mean_field.energy_nuc()), int(np.count_nonzero(frozen))
