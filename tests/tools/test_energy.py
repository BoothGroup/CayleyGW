"""The density matrix, the electron number and the total energy."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from conftest import sector_source
from pyscf import dft, scf

from cayleygw import (
    CayleyGW,
    ExactG0W0SelfEnergy,
    Sector,
    UpfoldedDysonHamiltonian,
    ValidationError,
    calculate_total_energy,
    density_matrix,
    diagonalize_upfolded,
    electron_number,
    galitskii_migdal_energy,
)


def _coupled_problem(rotation=None) -> UpfoldedDysonHamiltonian:
    """Return a two-orbital problem with two hole and two particle poles."""

    reference = np.diag([-1.0, 0.7]).astype(np.complex128)
    hole = np.asarray([[0.3, 0.1 + 0.2j], [0.2j, 0.4]])
    particle = np.asarray([[0.5, 0.2], [0.1 - 0.3j, 0.6]])
    if rotation is not None:
        reference = rotation @ reference @ rotation.conj().T
        hole, particle = rotation @ hole, rotation @ particle
    return UpfoldedDysonHamiltonian(
        reference,
        sector_source(Sector.HOLE, [-3.0, -2.2], hole),
        sector_source(Sector.PARTICLE, [1.9, 3.1], particle),
    )


def _source_free_spectrum(mean_field, positions=None):
    """Return the spectrum of the bare mean-field orbitals, with no self-energy pole."""

    energies = np.asarray(mean_field.mo_energy, dtype=np.float64)
    positions = np.arange(energies.size) if positions is None else np.asarray(positions)
    empty = np.empty((positions.size, 0), dtype=np.complex128)
    problem = UpfoldedDysonHamiltonian(
        np.diag(energies[positions]),
        sector_source(Sector.HOLE, [], empty),
        sector_source(Sector.PARTICLE, [], empty),
        mo_indices=tuple(int(position) for position in positions),
    )
    return diagonalize_upfolded(problem, verbose=0)


def test_density_and_energy_match_explicit_residue_sums() -> None:
    problem = _coupled_problem()
    spectrum = diagonalize_upfolded(problem, verbose=0)
    energies = np.asarray(spectrum.energies)
    orbitals = np.asarray(spectrum.eigenvectors)[problem.physical_slice]
    occupied = np.flatnonzero(energies < 0.0)

    density = density_matrix(spectrum, chemical_potential=0.0)
    expected = 2.0 * sum(np.outer(orbitals[:, n], orbitals[:, n].conj()) for n in occupied)
    np.testing.assert_allclose(density, expected, atol=1.0e-14)
    np.testing.assert_allclose(density, density.conj().T, atol=1.0e-14)
    assert not density.flags.writeable
    count = electron_number(spectrum, chemical_potential=0.0)
    assert count == pytest.approx(np.trace(expected).real, abs=1.0e-14)
    assert count == pytest.approx(2.0 * spectrum.physical_weight_below(0.0), abs=1.0e-14)

    # The occupied Green's function against the particle self-energy poles, and the
    # unoccupied Green's function against the hole self-energy poles.
    removal = sum(
        abs(np.vdot(orbitals[:, n], problem.particle.couplings[:, x])) ** 2
        / (energies[n] - problem.particle.poles[x])
        for n in occupied
        for x in range(2)
    )
    addition = sum(
        abs(np.vdot(orbitals[:, n], problem.hole.couplings[:, x])) ** 2
        / (problem.hole.poles[x] - energies[n])
        for n in np.flatnonzero(energies >= 0.0)
        for x in range(2)
    )
    assert removal < 0.0 and addition < 0.0 and abs(removal - addition) > 1.0e-3
    explicit = removal + addition

    # The same number is the integral of the self-energy with the Green's function
    # along the imaginary axis through the chemical potential.
    def integrand(t):
        z = 1j * np.tan(t)
        sigma = sum(
            (source.couplings / (z - source.poles)) @ source.couplings.conj().T
            for source in (problem.hole, problem.particle)
        )
        green = (orbitals / (z - energies)) @ orbitals.conj().T
        return float(np.trace(sigma @ green).real) / np.cos(t) ** 2

    nodes, weights = np.polynomial.legendre.leggauss(400)
    integral = 0.25 * sum(w * integrand(0.5 * np.pi * x) for x, w in zip(nodes, weights))
    assert integral == pytest.approx(explicit, abs=1.0e-10)
    for block_size in (1, 2, 256):
        energy = galitskii_migdal_energy(spectrum, chemical_potential=0.0, block_size=block_size)
        assert energy == pytest.approx(explicit, abs=1.0e-14)


def test_states_at_the_chemical_potential_are_unoccupied_and_poles_count_on_either_side() -> None:
    # A state at the chemical potential is not occupied.
    empty = np.empty((2, 0), dtype=np.complex128)
    bare = UpfoldedDysonHamiltonian(
        np.diag([-1.0, 0.5]).astype(np.complex128),
        sector_source(Sector.HOLE, [], empty),
        sector_source(Sector.PARTICLE, [], empty),
    )
    levels = diagonalize_upfolded(bare, verbose=0)
    at_the_upper_level = float(np.asarray(levels.energies)[1])
    assert electron_number(levels, chemical_potential=at_the_upper_level) == pytest.approx(
        2.0, abs=1.0e-14
    )

    problem = _coupled_problem()
    spectrum = diagonalize_upfolded(problem, verbose=0)
    energies = np.asarray(spectrum.energies)
    orbitals = np.asarray(spectrum.eigenvectors)[problem.physical_slice]
    poles = np.concatenate([problem.hole.poles, problem.particle.poles])
    couplings = np.column_stack([problem.hole.couplings, problem.particle.couplings])
    overlaps = np.abs(couplings.conj().T @ orbitals) ** 2

    def explicit(occupied, virtual):
        removal = overlaps[np.ix_(virtual, occupied)] / (
            energies[occupied][None, :] - poles[virtual][:, None]
        )
        addition = overlaps[np.ix_(~virtual, ~occupied)] / (
            poles[~virtual][:, None] - energies[~occupied][None, :]
        )
        return float(removal.sum() + addition.sum())

    # A state at the chemical potential is not occupied in the energy either.
    mu = float(energies[2])
    assert energies[0] < mu < energies[-1]
    expected = explicit(energies < mu, poles >= mu)
    assert abs(expected - explicit(energies <= mu, poles >= mu)) > 1.0e-3
    assert galitskii_migdal_energy(spectrum, chemical_potential=mu) == pytest.approx(
        expected, abs=1.0e-13
    )

    # A pole can be counted on either side of the chemical potential: its contraction with
    # all the states sums to zero. Only the occupation of the states decides the energy.
    pole = float(problem.hole.poles[1])
    just_above = float(np.nextafter(pole, np.inf))
    assert not np.any((energies >= pole) & (energies < just_above))
    at_the_pole = galitskii_migdal_energy(spectrum, chemical_potential=pole)
    assert at_the_pole == pytest.approx(explicit(energies < pole, poles >= pole), abs=1.0e-13)
    assert at_the_pole == pytest.approx(
        galitskii_migdal_energy(spectrum, chemical_potential=just_above), abs=1.0e-12
    )
    assert np.max(np.abs(np.sum(overlaps / (energies[None, :] - poles[:, None]), axis=1))) < 1.0e-12


def test_a_unitary_change_of_the_physical_basis_rotates_the_density_only() -> None:
    rng = np.random.default_rng(42)
    rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    spectrum = diagonalize_upfolded(_coupled_problem(), verbose=0)
    rotated = diagonalize_upfolded(_coupled_problem(rotation), verbose=0)

    density = density_matrix(spectrum, chemical_potential=0.0)
    np.testing.assert_allclose(
        density_matrix(rotated, chemical_potential=0.0),
        rotation @ density @ rotation.conj().T,
        atol=1.0e-13,
    )
    assert electron_number(rotated, chemical_potential=0.0) == pytest.approx(
        electron_number(spectrum, chemical_potential=0.0), abs=1.0e-13
    )
    assert galitskii_migdal_energy(rotated, chemical_potential=0.0) == pytest.approx(
        galitskii_migdal_energy(spectrum, chemical_potential=0.0), abs=1.0e-13
    )


@pytest.mark.pyscf
def test_without_a_self_energy_the_total_energy_is_the_hartree_fock_energy(water_rhf) -> None:
    mu = 0.5 * (water_rhf.mo_energy[4] + water_rhf.mo_energy[5])
    result = calculate_total_energy(
        _source_free_spectrum(water_rhf), water_rhf, chemical_potential=mu
    )
    assert result.galitskii_migdal == 0.0
    assert result.electron_number == pytest.approx(10.0, abs=1.0e-12)
    assert result.hartree_fock == pytest.approx(water_rhf.e_tot, abs=1.0e-9)
    assert result.total == result.hartree_fock
    assert result.chemical_potential == mu

    # The 1s orbital left out of the spectrum is doubly occupied in the density.
    frozen = calculate_total_energy(
        _source_free_spectrum(water_rhf, positions=range(1, 7)), water_rhf, chemical_potential=mu
    )
    assert frozen.electron_number == pytest.approx(10.0, abs=1.0e-12)
    assert frozen.total == pytest.approx(water_rhf.e_tot, abs=1.0e-9)


@pytest.mark.pyscf
def test_the_cayley_energy_and_electron_number_converge_to_the_exact_ones(water_rhf) -> None:
    exact = ExactG0W0SelfEnergy.from_mean_field(water_rhf)
    mu = exact.reference.chemical_potential
    untruncated = UpfoldedDysonHamiltonian(
        np.diag(exact.reference.mo_energy),
        exact.hole,
        exact.particle,
        static_correction=exact.static_correction,
    )
    reference = calculate_total_energy(
        diagonalize_upfolded(untruncated, verbose=0), water_rhf, chemical_potential=mu
    )
    assert reference.galitskii_migdal < 0.0
    assert abs(reference.electron_number - 10.0) < 1.0e-2

    gw = CayleyGW(water_rhf, omega_p=1.0, n_q=256, native_threads=1, verbose=0)
    gw.kernel(7)
    result = calculate_total_energy(gw.spectrum, water_rhf)
    assert result.chemical_potential == pytest.approx(mu, abs=1.0e-12)
    assert result.electron_number == pytest.approx(reference.electron_number, abs=1.0e-6)
    assert result.total == pytest.approx(reference.total, abs=1.0e-6)
    assert electron_number(gw.spectrum) == pytest.approx(result.electron_number, abs=1.0e-12)

    frozen = CayleyGW(water_rhf, omega_p=1.0, n_q=256, frozen=1, native_threads=1, verbose=0)
    frozen.kernel(7)
    frozen_result = calculate_total_energy(frozen.spectrum, water_rhf)
    assert frozen_result.electron_number == pytest.approx(
        electron_number(frozen.spectrum) + 2.0, abs=1.0e-12
    )
    assert abs(frozen_result.electron_number - 10.0) < 1.0e-2


@pytest.mark.pyscf
def test_invalid_inputs_are_refused(water_rhf) -> None:
    spectrum = diagonalize_upfolded(_coupled_problem(), verbose=0)
    for call in (density_matrix, electron_number, galitskii_migdal_energy):
        with pytest.raises(ValidationError, match="DysonSpectrum"):
            call(object(), chemical_potential=0.0)
        with pytest.raises(ValidationError, match="chemical_potential is required"):
            call(spectrum)
        with pytest.raises(ValidationError, match="finite real"):
            call(spectrum, chemical_potential=np.inf)
    for block_size in (0, 1.5, True):
        with pytest.raises(ValidationError, match="block_size"):
            galitskii_migdal_energy(spectrum, chemical_potential=0.0, block_size=block_size)
    with pytest.raises(ValidationError, match="orbitals of mean_field"):
        calculate_total_energy(spectrum, water_rhf, chemical_potential=0.0)
    empty = np.empty((3, 0), dtype=np.complex128)
    out_of_range = UpfoldedDysonHamiltonian(
        np.diag(water_rhf.mo_energy[:3]),
        sector_source(Sector.HOLE, [], empty),
        sector_source(Sector.PARTICLE, [], empty),
        mo_indices=(0, 1, 99),
    )
    with pytest.raises(ValidationError, match="orbitals of mean_field"):
        calculate_total_energy(
            diagonalize_upfolded(out_of_range, verbose=0), water_rhf, chemical_potential=0.0
        )
    with pytest.raises(ValidationError, match="doubly occupied"):
        calculate_total_energy(
            _source_free_spectrum(water_rhf, positions=range(6)), water_rhf, chemical_potential=0.0
        )


@pytest.mark.pyscf
def test_a_mean_field_the_spectrum_was_not_built_from_is_refused(water_rhf) -> None:
    spectrum = _source_free_spectrum(water_rhf)
    stretched = water_rhf.mol.copy()
    stretched.set_geom_(1.1 * water_rhf.mol.atom_coords(), unit="Bohr")
    other = scf.RHF(stretched).run(verbose=0)
    with pytest.raises(ValidationError, match="not built from mean_field"):
        calculate_total_energy(spectrum, other, chemical_potential=0.0)
    for unsupported in (scf.ROHF(water_rhf.mol).run(verbose=0), scf.RHF(water_rhf.mol), object()):
        with pytest.raises(ValidationError):
            calculate_total_energy(spectrum, unsupported, chemical_potential=0.0)
    # The same determinant in orbitals with a complex phase is refused, not truncated.
    phased = copy.copy(water_rhf)
    phased.mo_coeff = np.exp(0.3j) * water_rhf.mo_coeff
    with pytest.raises(ValidationError, match="complex orbitals"):
        calculate_total_energy(spectrum, phased, chemical_potential=0.0)


def _one_pole_spectrum(mean_field, imaginary):
    """Return the spectrum of one particle pole coupled to two orbitals with a relative phase."""

    n = mean_field.mo_energy.size
    coupling = np.zeros((n, 1), dtype=np.complex128)
    coupling[3:5, 0] = 0.3, 0.3 + 1j * imaginary
    problem = UpfoldedDysonHamiltonian(
        np.diag(mean_field.mo_energy),
        sector_source(Sector.HOLE, [], np.empty((n, 0), dtype=np.complex128)),
        sector_source(Sector.PARTICLE, [2.0], coupling),
    )
    return diagonalize_upfolded(problem, verbose=0)


@pytest.mark.pyscf
def test_a_small_imaginary_part_of_the_density_is_dropped(water_rhf) -> None:
    # A Toeplitz sector with a partly determined terminal block leaves an imaginary part of
    # this size. The conjugate spectrum is as valid, and the two must give one energy.
    spectrum = _one_pole_spectrum(water_rhf, 1.0e-6)
    imaginary = np.linalg.norm(density_matrix(spectrum, chemical_potential=0.0).imag)
    assert 1.0e-8 < imaginary < 1.0e-6
    result = calculate_total_energy(spectrum, water_rhf, chemical_potential=0.0)
    conjugate = calculate_total_energy(
        _one_pole_spectrum(water_rhf, -1.0e-6), water_rhf, chemical_potential=0.0
    )
    real = calculate_total_energy(
        _one_pole_spectrum(water_rhf, 0.0), water_rhf, chemical_potential=0.0
    )
    assert result.total == pytest.approx(conjugate.total, abs=1.0e-12)
    assert result.total == pytest.approx(real.total, abs=1.0e-9)
    assert result.total != real.total


@pytest.mark.pyscf
def test_a_complex_density_is_refused(water_rhf) -> None:
    with pytest.raises(ValidationError, match="not real"):
        calculate_total_energy(
            _one_pole_spectrum(water_rhf, 0.3), water_rhf, chemical_potential=0.0
        )


@pytest.mark.pyscf
def test_a_kohn_sham_reference_gives_its_own_hartree_fock_functional(water_rhf) -> None:
    # Hartree-Fock exchange and the mean field's own fitted integrals, not its functional.
    mean_field = dft.RKS(water_rhf.mol, xc="pbe").density_fit().run(verbose=0)
    result = calculate_total_energy(
        _source_free_spectrum(mean_field), mean_field, chemical_potential=0.0
    )
    hartree_fock = scf.RHF(water_rhf.mol).density_fit(auxbasis=mean_field.with_df.auxbasis)
    expected = hartree_fock.energy_tot(mean_field.make_rdm1())
    assert result.total == pytest.approx(expected, abs=1.0e-9)
