# copyright ############################### #
# This file is part of the Xcoll package.   #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import warnings
from pathlib import Path
import numpy as np
import pytest

import xtrack as xt
import xcoll as xc
from xtrack.particles import pdg
from xcoll.scattering_routines.fluka.ip_collision import (_assert_field_free,
                                                          _check_alpha_opposite,
                                                          _check_separation,
                                                          _reference_opposite)


path = Path(__file__).parent / 'data'


def _short_line(elements):
    names = [nn for nn, _ in elements]
    line = xt.Line(elements=[ee for _, ee in elements], element_names=names)
    line.particle_ref = xt.Particles.reference_from_pdg_id('Pb208', p0c=6.8e12*82)
    return line


@pytest.mark.parametrize("kick_ds", [0.1, -0.1, 0.3],
                         ids=["kick after", "kick before (wrap)", "kick outside"])
def test_field_free_around_ip(kick_ds):
    # The IP is at the start of the line, so a kick before it is at the end
    if kick_ds > 0:
        elements = [('ip', xt.Marker()), ('d1', xt.Drift(length=kick_ds)),
                    ('kick', xt.Multipole(knl=[1e-6])), ('d2', xt.Drift(length=2.))]
    else:
        elements = [('ip', xt.Marker()), ('d1', xt.Drift(length=2.)),
                    ('kick', xt.Multipole(knl=[1e-6])), ('d2', xt.Drift(length=-kick_ds))]
    line = _short_line(elements)
    if abs(kick_ds) < 0.251:
        with pytest.raises(ValueError, match="kick"):
            _assert_field_free(line, 'ip', 0.251)
    else:
        _assert_field_free(line, 'ip', 0.251)


def test_ip_collision_bad_input():
    line = _short_line([('ip', xt.Marker()), ('d1', xt.Drift(length=1.))])
    kwargs = {'nemitt_x': 2.5e-6, 'nemitt_y': 2.5e-6, 'sigma_z': 0.08}
    with pytest.raises(ValueError, match="interaction"):
        xc.generate_fluka_ip_collision(line, 'ip', 10, interaction='diffractive', **kwargs)
    with pytest.raises(ValueError, match="not found"):
        xc.generate_fluka_ip_collision(line, 'ip5', 10, **kwargs)
    # A reference particle without PDG id: the species is unknown
    line.particle_ref = xt.Particles(p0c=6.8e12)
    with pytest.raises(ValueError, match="PDG id"):
        xc.generate_fluka_ip_collision(line, 'ip', 10, **kwargs)
    with pytest.raises(ValueError, match="PDG id"):
        line.xcoll.generate_fluka_ip_collision('ip', 10, **kwargs)
    # The tracker must be built
    line = _short_line([('ip', xt.Marker()), ('d1', xt.Drift(length=1.))])
    with pytest.raises(ValueError, match="build tracker"):
        xc.generate_fluka_ip_collision(line, 'ip', 10, **kwargs)


def test_ip_collision_alpha_opposite():
    opposite = {'alfx': 1e-3, 'alfy': -5e-3}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _check_alpha_opposite(opposite)
    with pytest.warns(UserWarning, match=r"in y is 3\.9% too small"):
        _check_alpha_opposite({'alfx': 1e-3, 'alfy': -0.2})
    with pytest.raises(ValueError, match="alfx"):
        _check_alpha_opposite({'alfx': 1.2, 'alfy': 0.})


def test_ip_collision_separation():
    sigma = 10e-6
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _check_separation(2e-6, -3e-6, sigma, sigma)
    with pytest.warns(UserWarning, match=r"separated by .* \(1\.5 sigma\) in y"):
        _check_separation(0., -15e-6, sigma, sigma)


@pytest.mark.parametrize("species_opposite", [None, 'proton', 2212, 'O16'])
def test_ip_collision_opposite_beam_rigidity(species_opposite):
    ref = xt.Particles.reference_from_pdg_id('Pb208', p0c=6.8e12*82)
    ref_opposite = _reference_opposite(ref, species_opposite)
    if species_opposite is None:
        assert ref_opposite.pdg_id[0] == ref.pdg_id[0]
    elif species_opposite == 'O16':
        assert ref_opposite.pdg_id[0] == pdg.get_pdg_id_from_name('O16')
    else:
        assert ref_opposite.pdg_id[0] == 2212
    assert np.isclose(ref_opposite.p0c[0] / abs(ref_opposite.q0), 6.8e12)


def test_ip_collision_seed(monkeypatch):
    # Without a seed, every call draws a new one (for the bunch and FLUKA); a given
    # seed always gives the same bunch; numpy's global random state is left unchanged.
    # The function is stopped where the bunch is generated, and the first random
    # number of the bunch is recorded: no FLUKA.
    from xcoll.scattering_routines.fluka import ip_collision
    first_draws = []

    class _StopAtBunch(Exception):
        pass

    def fake_generate_longitudinal_coordinates(*args, **kw):
        first_draws.append(np.random.random())
        raise _StopAtBunch

    monkeypatch.setattr(ip_collision.xp, 'generate_longitudinal_coordinates',
                        fake_generate_longitudinal_coordinates)

    # Open twiss of a short line (this builds the tracker, which draws random numbers,
    # so it is done before seeding below)
    line = _short_line([('ip', xt.Marker()), ('d1', xt.Drift(length=1.))])
    twiss = line.twiss(betx=0.5, bety=0.5)

    def call(seed=None):
        with pytest.raises(_StopAtBunch):
            xc.generate_fluka_ip_collision(line, 'ip', 10, nemitt_x=2.5e-6, nemitt_y=2.5e-6,
                                           sigma_z=0.08, twiss=twiss, seed=seed)

    np.random.seed(42)
    expected = np.random.random(5)
    np.random.seed(42)
    call()
    call()
    call(seed=5656565)
    call(seed=5656565)
    # Global state untouched by the calls
    assert np.allclose(np.random.random(5), expected)
    # Different bunches without a seed
    assert first_draws[0] != first_draws[1]
    # The given seed is used, and gives the same bunch every time
    assert first_draws[2] == np.random.RandomState(5656565).random()
    assert first_draws[3] == first_draws[2]


@pytest.mark.fluka
@pytest.mark.parametrize("species, species_opposite, interaction",
                         [['Pb208', None, 'inelastic'], ['proton', None, 'inelastic'],
                          ['proton', 'Pb208', 'inelastic']],
                         ids=["Pb-Pb", "p-p", "p-Pb"])
def test_ip_collision(species, species_opposite, interaction):
    env = xt.load(path / 'sequence_lhc_run3_b1.json')
    line = env['lhcb1']
    line.build_tracker()
    pdg_id = pdg.get_pdg_id_from_name(species)
    q = pdg.get_properties_from_pdg_id(pdg_id)[0]
    ref = xt.Particles.reference_from_pdg_id(pdg_id, p0c=6.8e12*q)
    num_particles = 20
    old_relative_length = xc.fluka.engine.relative_length_fortran_array

    part = xc.generate_fluka_ip_collision(line, 'ip1', num_particles, particle_ref=ref,
                                          species_opposite=species_opposite,
                                          interaction=interaction, nemitt_x=1.65e-6,
                                          nemitt_y=1.65e-6, sigma_z=0.08, seed=5656565)

    # FLUKA is stopped and its settings restored
    assert not xc.fluka.engine.is_running()
    assert not xc.fluka.engine._beam_beam
    assert xc.fluka.engine.relative_length_fortran_array == old_relative_length
    assert line.particle_ref.pdg_id[0] == 2212
    # The particles are back at the IP
    alive = part.state > 0
    assert np.any(alive)
    assert np.allclose(part.s[alive], line.get_table()['s', 'ip1'], atol=1e-9)
    # The particles collided: there are secondaries
    assert np.any(part.parent_particle_id[alive] != part.particle_id[alive])
    # The products fit in the particle arrays (as large as FLUKA's): if all slots
    # are used, products may have been dropped
    assert np.sum(part.state > xt.particles.LAST_INVALID_STATE) < part._capacity
    if species == 'Pb208':
        # Nuclear fragments
        assert np.any(part.pdg_id[alive] != pdg_id)
