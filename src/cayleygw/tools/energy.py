r"""The density matrix, electron number and total energy of a Dyson spectrum.

For a restricted reference the spin-summed one-particle density matrix is

.. math::

   \gamma = 2 \sum_{E_n < \mu} \psi_n \psi_n^\dagger,

over the Dyson orbitals :math:`\psi_n` of the charged states below the chemical
potential :math:`\mu`. Its trace is the electron number. The total energy is the
Hartree-Fock functional of :math:`\gamma` plus the Galitskii-Migdal correlation
energy,

.. math::

   E_{GM} = \frac{1}{2\pi} \int_{-\infty}^{\infty} d\omega\,
            \mathrm{Tr}\left[\Sigma_c(\mu + i\omega)\, G(\mu + i\omega)\right]
          = \sum_{E_n < \mu} \sum_{d_x \ge \mu}
            \frac{|\psi_n^\dagger W_x|^2}{E_n - d_x}
          + \sum_{E_n \ge \mu} \sum_{d_x < \mu}
            \frac{|\psi_n^\dagger W_x|^2}{d_x - E_n},

where :math:`d_x` and :math:`W_x` are the self-energy poles and couplings of
both sectors and :math:`G` is the Dyson Green's function. The first sum
contracts the occupied Green's function with the virtual self-energy and the
second the virtual Green's function with the occupied self-energy. For the
mean-field Green's function the two are equal and the integral is twice the
first, which is what ``energy.galitskii_migdal`` of ``momentGW`` returns; for
the Dyson Green's function they differ and the integral is their sum. Every
pole is used whatever its weight and nothing is renormalized, so one-shot
:math:`G_0W_0` does not return the reference's electron number. All energies
are in Hartree.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._helpers.errors import ValidationError
from .._helpers.tools.energy import (
    _hartree_fock_energy,
    _occupied_dyson_orbitals,
    _pole_contraction,
    _resolved_chemical_potential,
)
from .._helpers.validate import ComplexArray, _check
from .records.energy import TotalEnergyResult
from .records.upfold import DysonSpectrum


def density_matrix(
    spectrum: DysonSpectrum, *, chemical_potential: float | None = None
) -> ComplexArray:
    """Return the spin-summed one-particle density matrix over the physical orbitals.

    Args:
        spectrum: Result of :func:`diagonalize_upfolded`.
        chemical_potential: Energy in Hartree between removal and addition
            poles; by default the center of the Cayley map of the realization.

    Returns:
        Read-only Hermitian matrix, twice the sum of the outer products of the
        Dyson orbitals of the states strictly below the chemical potential.

    Raises:
        ValidationError: If ``spectrum`` is not a :class:`DysonSpectrum` or
            there is no chemical potential to use.
    """

    if not isinstance(spectrum, DysonSpectrum):
        raise ValidationError("spectrum must be a DysonSpectrum")
    mu = _resolved_chemical_potential(spectrum, chemical_potential)
    _, orbitals = _occupied_dyson_orbitals(spectrum, mu)
    return _check.readonly_complex(2.0 * (orbitals @ orbitals.conj().T), "density matrix")


def electron_number(spectrum: DysonSpectrum, *, chemical_potential: float | None = None) -> float:
    """Return the electron number of the physical orbitals, the trace of the density matrix.

    It is twice the physical weight below the chemical potential and leaves out
    the electrons of a frozen core, which :func:`calculate_total_energy` adds.

    Args:
        spectrum: Result of :func:`diagonalize_upfolded`.
        chemical_potential: Energy in Hartree between removal and addition
            poles; by default the center of the Cayley map of the realization.

    Returns:
        The trace of :func:`density_matrix`.

    Raises:
        ValidationError: If ``spectrum`` is not a :class:`DysonSpectrum` or
            there is no chemical potential to use.
    """

    density = density_matrix(spectrum, chemical_potential=chemical_potential)
    return float(np.trace(density).real)


def galitskii_migdal_energy(
    spectrum: DysonSpectrum,
    *,
    chemical_potential: float | None = None,
    block_size: int = 256,
) -> float:
    """Return the Galitskii-Migdal correlation energy of a restricted Dyson spectrum.

    The energy is the contraction of the Dyson orbitals below the chemical
    potential with the self-energy poles at or above it, plus that of the
    orbitals at or above it with the poles below. Only the occupation of the
    states decides it: a pole can be counted on either side, since its
    contraction with all the states sums to zero. It is a correlation energy,
    not a total energy; :func:`calculate_total_energy` adds the Hartree-Fock
    functional of the same density matrix.

    Args:
        spectrum: Result of :func:`diagonalize_upfolded`.
        chemical_potential: Energy in Hartree between removal and addition
            poles; by default the center of the Cayley map of the realization.
        block_size: Self-energy poles contracted together; memory against speed.

    Returns:
        The correlation energy in Hartree.

    Raises:
        ValidationError: If ``spectrum`` is not a :class:`DysonSpectrum`,
            ``block_size`` is not a positive integer, or there is no chemical
            potential to use.
    """

    if not isinstance(spectrum, DysonSpectrum):
        raise ValidationError("spectrum must be a DysonSpectrum")
    block = _check.positive_integer(block_size, "block_size")
    mu = _resolved_chemical_potential(spectrum, chemical_potential)
    problem = spectrum.problem
    energies = np.asarray(spectrum.energies)
    orbitals = np.asarray(spectrum.eigenvectors)[problem.physical_slice]
    poles = np.concatenate([np.asarray(problem.hole.poles), np.asarray(problem.particle.poles)])
    couplings = np.column_stack(
        [np.asarray(problem.hole.couplings), np.asarray(problem.particle.couplings)]
    )
    occupied = energies < mu
    virtual = poles >= mu
    removal = _pole_contraction(
        energies[occupied], orbitals[:, occupied], poles[virtual], couplings[:, virtual], block
    )
    addition = _pole_contraction(
        energies[~occupied], orbitals[:, ~occupied], poles[~virtual], couplings[:, ~virtual], block
    )
    return removal - addition


def calculate_total_energy(
    spectrum: DysonSpectrum,
    mean_field: Any,
    *,
    chemical_potential: float | None = None,
    block_size: int = 256,
) -> TotalEnergyResult:
    """Return the electron number and the total energy of a restricted Dyson spectrum.

    The total energy is the Hartree-Fock functional of the correlated density
    matrix, with the Coulomb and exchange matrices rebuilt from it by
    ``mean_field.get_jk`` and the nuclear repulsion included, plus the
    Galitskii-Migdal correlation energy. A frozen core is doubly occupied in
    the density matrix and counted in the electron number.

    Args:
        spectrum: Result of :func:`diagonalize_upfolded`.
        mean_field: The PySCF mean field the spectrum was built from.
        chemical_potential: Energy in Hartree between removal and addition
            poles; by default the center of the Cayley map of the realization.
        block_size: Self-energy poles contracted together; memory against speed.

    Returns:
        The chemical potential, the electron number, the Hartree-Fock
        functional and the correlation energy; ``total`` is their sum.

    Raises:
        ValidationError: If ``spectrum`` is not a :class:`DysonSpectrum`,
            ``mean_field`` is not a converged closed-shell RHF or RKS or not the
            one the spectrum was built from, the density
            matrix is not real, ``block_size`` is not a positive integer, or
            there is no chemical potential to use.
    """

    density = density_matrix(spectrum, chemical_potential=chemical_potential)
    mu = _resolved_chemical_potential(spectrum, chemical_potential)
    hartree_fock, n_frozen = _hartree_fock_energy(mean_field, density, spectrum.problem)
    return TotalEnergyResult(
        chemical_potential=mu,
        electron_number=float(np.trace(density).real) + 2.0 * n_frozen,
        hartree_fock=hartree_fock,
        galitskii_migdal=galitskii_migdal_energy(
            spectrum, chemical_potential=mu, block_size=block_size
        ),
    )
