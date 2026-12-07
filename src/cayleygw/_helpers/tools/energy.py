"""Private helpers of :mod:`cayleygw.tools.energy`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .. import tolerances as limits
from ..errors import ValidationError
from ..pyscf import RestrictedPySCFAdapter
from ..validate import ComplexArray, FloatArray, _check
from .spectrum import _chemical_potential_from_problem

if TYPE_CHECKING:
    from ...tools.records.upfold import DysonSpectrum
    from ...upfold import UpfoldedDysonHamiltonian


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


def _pole_contraction(
    energies: FloatArray,
    orbitals: ComplexArray,
    poles: FloatArray,
    couplings: ComplexArray,
    block: int,
) -> float:
    """Return the sum of ``|W_x^dagger psi_n|^2 / (E_n - d_x)`` over the states and poles given."""

    result = 0.0
    for start in range(0, poles.size, block):
        stop = start + block
        overlaps = couplings[:, start:stop].conj().T @ orbitals
        denominators = energies[None, :] - poles[start:stop, None]
        result += float(np.sum(np.abs(overlaps) ** 2 / denominators))
    return result


def _hartree_fock_energy(
    mean_field: Any, density: ComplexArray, problem: UpfoldedDysonHamiltonian
) -> tuple[float, int]:
    """Return the Hartree-Fock functional of a physical density matrix and the frozen count.

    The density matrix is embedded in the mean field's orbitals with every
    occupied orbital outside the problem doubly occupied, and the Coulomb
    and exchange matrices are rebuilt from it. The energy includes the nuclear
    repulsion.
    """

    if np.iscomplexobj(getattr(mean_field, "mo_coeff", None)):
        raise ValidationError("complex orbitals are not supported")
    RestrictedPySCFAdapter(mean_field)  # refuses all but a converged closed-shell RHF or RKS
    coefficients = np.asarray(mean_field.mo_coeff, dtype=np.float64)
    occupations = np.asarray(mean_field.mo_occ, dtype=np.float64)
    nmo = coefficients.shape[1]
    indices = np.arange(nmo) if problem.mo_indices is None else np.asarray(problem.mo_indices)
    if indices.size != density.shape[0] or (indices.size and int(indices.max()) >= nmo):
        raise ValidationError("the spectrum's physical orbitals are not orbitals of mean_field")
    frozen = np.ones(nmo, dtype=bool)
    frozen[indices] = False
    if np.any(np.abs(occupations[frozen] - 2.0) > limits.REFERENCE_TOLERANCE):
        raise ValidationError("an orbital outside the spectrum must be doubly occupied")
    levels = np.diag(np.asarray(mean_field.mo_energy)[indices])
    if np.max(np.abs(problem.reference_operator - levels)) > limits.REFERENCE_TOLERANCE:
        raise ValidationError("the spectrum was not built from mean_field: orbital energies differ")
    full = np.zeros((nmo, nmo), dtype=np.complex128)
    full[np.ix_(indices, indices)] = density
    full[frozen, frozen] = 2.0
    # The complex conjugate of a realization conserves the same moments, and the real
    # part is the mean of the two densities. The imaginary part enters only squared.
    if float(np.linalg.norm(density.imag)) > limits.DENSITY_IMAGINARY_TOLERANCE:
        raise ValidationError("the density matrix is not real")
    density_ao = coefficients @ full.real @ coefficients.T
    core = np.asarray(mean_field.get_hcore())
    coulomb, exchange = mean_field.get_jk(mean_field.mol, density_ao)
    fock = core + coulomb - 0.5 * exchange
    electronic = 0.5 * float(np.einsum("ij,ji->", density_ao, core + fock))
    return electronic + float(mean_field.energy_nuc()), int(np.count_nonzero(frozen))
