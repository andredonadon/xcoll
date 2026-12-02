# copyright ############################### #
# This file is part of the Xcoll package.   #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import math
import numpy as np
from numbers import Number
from warnings import warn

import xtrack as xt
import xpart as xp
from xtrack.particles import pdg


INTERACTION_TYPES = {'inelastic': 1.0, 'elastic': 10.0, 'emd': 100.0}

# Element types that leave a particle on a straight line around the IP
_FIELD_FREE_TYPES = 'Drift.*|Marker|Limit.*'


def generate_fluka_ip_collision(line, ip, num_particles, *, nemitt_x, nemitt_y, sigma_z,
                                particle_ref=None, species_opposite=None, interaction='inelastic',
                                nemitt_opposite=None, sigma_dpp_opposite=None, line_opposite=None,
                                twiss=None, assembly='lhc_ippipe', pipe_length=0.502,
                                seed=None, verbose=False, _capacity=None):
    """
    Generate the products of collisions with the opposite beam at an IP, with FLUKA.

    A matched Gaussian bunch is built at the IP and every particle of it is
    forced to collide once with the opposite beam (FLUKA beam-beam source). The
    returned particles (products and surviving primaries) are at the IP and
    can be tracked from there, e.g.
    ``line.track(part, ele_start=ip, ele_stop=ip, num_turns=...)``.

    FLUKA is started and stopped inside this function, so it cannot be
    running already. The collision only happens here: on later turns the
    particles pass the IP without interacting again (a second luminosity
    interaction is many orders of magnitude less likely than the first).
    The weights are those returned by FLUKA: they are not normalised to the
    luminosity or to a cross section.

    The collision position along the IP is sampled by FLUKA from a Gaussian of
    the luminous-region length (from ``sigma_z``, the beam sizes and the
    crossing angles, hourglass neglected), cut at four sigma. The particles
    are moved to the start of that region and back to the IP on straight
    lines, so the line must be field free there. Approximations:

    - the colliding particles are drawn from the full matched bunch, and
      their position along the bunch is not related to the collision
      position. FLUKA accounts for the overlap of the two beams by starting
      the products at the collision point divided by sqrt(2) in x and y
      (around the reference trajectory, as for two equal head-on beams, and
      without changing their angles). With a crossing angle, the spread of
      the colliding particles in the crossing plane is larger:
      sigma*sqrt((2*phi**2 + 1)/(2*phi**2 + 2)), with phi the Piwinski angle;
    - FLUKA samples the opposite particle's angle from the divergence and
      closed orbit of the opposite beam, independently of the transverse
      position of the collision;
    - the products are transported by FLUKA through the pipe, which starts
      at the start of the luminous region: the length of pipe after the
      collision is ``pipe_length`` minus half the region instead of half
      ``pipe_length``. This only matters for products at large angles that
      hit the pipe.

    These approximations shift the products by up to about one beam sigma at
    the IP. This matters only for products close to the beam rigidity (e.g.
    elastic or diffractive protons), whose losses depend on their betatron
    amplitude. A separation of the beams at the IP is not taken into account
    (a warning is given above half a sigma), and crab cavities are not
    modelled.

    Notes
    -----
    - Every particle collides once: the weights must be scaled by the
      luminosity and the cross section of the chosen interaction. Each
      interaction type needs its own call.
    - For Pb-Pb, the main secondary beams come from electromagnetic
      dissociation (``'emd'``, Pb207 and Pb206) and from bound-free pair
      production (Pb81+), which FLUKA does not simulate; hadronic collisions
      (``'inelastic'``) have a much smaller cross section.
    - Use ``line_opposite`` where the two beams are not mirror images, e.g.
      at IP2 and IP8 with the spectrometer bumps.

    Parameters
    ----------
    line : xtrack.Line
        Line of the tracked beam, with its tracker built. Its optics are used
        for both species, which have the same rigidity.
    ip : str
        Name of the element at the interaction point.
    num_particles : int
        Number of colliding particles of the tracked beam.
    nemitt_x, nemitt_y : float
        Normalised emittances of the tracked beam [m].
    sigma_z : float
        RMS bunch length of both beams [m].
    particle_ref : xtrack.Particles, optional
        Reference particle of the tracked beam (species and momentum). If
        ``None``, the reference particle of the line, which must have a PDG
        id set.
    species_opposite : str or int, optional
        Species of the opposite beam, as a name (``'proton'``, ``'Pb208'``) or a
        PDG id. Its momentum gives the same rigidity as the tracked beam. If
        ``None``, the same species as the tracked beam.
    interaction : str, optional
        ``'inelastic'`` (default), ``'elastic'`` or ``'emd'``
        (electromagnetic dissociation). Elastic collisions between two nuclei
        are not available in FLUKA.
    nemitt_opposite : tuple of float, optional
        Normalised emittances ``(nemitt_x, nemitt_y)`` of the opposite beam [m].
        If ``None``, those of the tracked beam.
    sigma_dpp_opposite : float, optional
        RMS momentum spread of the opposite beam. If ``None``, matched to the RF
        bucket for ``sigma_z`` (on ``line_opposite``, or on ``line``).
    line_opposite : xtrack.Line, optional
        Line of the opposite beam, in its own frame (as the LHC beam 2 lines
        of Xsuite), containing ``ip``: its optics and closed-orbit angles at
        the IP are used, and give the crossing angle. If ``None``, the tracked
        beam is mirrored through the IP (both beams mirror images).
    twiss : xtrack.TwissTable, optional
        Twiss of ``line``. If ``None``, computed.
    assembly : str, optional
        FLUKA assembly of the vacuum pipe in which the collisions happen.
        Default ``'lhc_ippipe'``.
    pipe_length : float, optional
        Length of that pipe [m]. The collision positions are sampled within
        it, and the line must be field free over ``pipe_length/2`` on both
        sides of the IP. Default ``0.502``.
    seed : int, optional
        Seed for FLUKA and for the bunch. If ``None``, a new seed is drawn for
        every call. Numpy's global random state is left unchanged.
    verbose : bool, optional
        Print the FLUKA engine output.
    _capacity : int, optional
        Size of the returned particles object. Default 400 times
        ``num_particles`` for ions and 20 times for protons, to leave room for
        the products.

    Returns
    -------
    part : xtrack.Particles
        Particles at the IP.
    """
    import xcoll as xc

    # Checks that need neither twiss nor FLUKA
    if interaction not in INTERACTION_TYPES:
        raise ValueError(f"`interaction` must be one of {list(INTERACTION_TYPES)} "
                       + f"(got {interaction!r}).")
    particle_ref = _resolve_particle_ref(line, particle_ref)
    ref_opposite = _reference_opposite(particle_ref, species_opposite)
    _assert_field_free(line, ip, pipe_length / 2)
    if xc.fluka.engine.is_running():
        raise RuntimeError("The FLUKA engine is already running. Stop it before "
                         + "generating IP collisions: they need their own FLUKA run.")
    if not line._has_valid_tracker():
        raise ValueError("Please build tracker before generating IP collisions!")
    num_particles = int(num_particles)
    if nemitt_opposite is None:
        nemitt_opposite = (nemitt_x, nemitt_y)

    # The bunch is generated with numpy's global generator (xpart): it is seeded just
    # before the bunch, and its state is restored afterwards. Without a seed, a new one
    # is drawn for the bunch and FLUKA, so that every call gives a different bunch.
    if seed is None:
        seed = int(np.random.default_rng().integers(1, 900_000_000))
    random_state = np.random.get_state()
    try:
        if twiss is None:
            twiss = line.twiss()
        opposite = _opposite_beam_at_ip(twiss, ip, line_opposite=line_opposite)
        _check_alpha_opposite(opposite)
        row = twiss.rows[ip]

        # Direction of the opposite beam for FLUKA, from its orbit at the IP (FLUKA's lab
        # momentum is (-x', +y') in the opposite beam's frame): theta2 >= 0 (angle to -z),
        # phi_ir the plane angle in degrees. Includes the sign of the crossing angle.
        theta2 = math.atan(math.hypot(opposite['px'], opposite['py']))
        phi_ir = math.degrees(math.atan2(opposite['py'], -opposite['px']))

        _, A_this, _, _ = pdg.get_properties_from_pdg_id(particle_ref.pdg_id[0])
        _, A_opposite, Z_opposite, _ = pdg.get_properties_from_pdg_id(ref_opposite.pdg_id[0])
        bg_this = particle_ref.beta0[0] * particle_ref.gamma0[0]
        bg_opposite = ref_opposite.beta0[0] * ref_opposite.gamma0[0]

        # Divergence of the opposite beam at the IP (used by FLUKA without optics)
        sigma_px_opposite = (nemitt_opposite[0] / bg_opposite
                             * (1 + opposite['alfx']**2) / opposite['betx'])**0.5
        sigma_py_opposite = (nemitt_opposite[1] / bg_opposite
                             * (1 + opposite['alfy']**2) / opposite['bety'])**0.5

        # FLUKA samples the collision position with the luminous-region length: for two
        # Gaussian bunches of rms length sigma_z crossing with half-angles theta_x/y
        # (Piwinski, hourglass neglected)
        #   sigma_lum = sigma_z / sqrt(2)
        #               / sqrt(1 + (theta_x sigma_z/sigma_x)^2 + (theta_y sigma_z/sigma_y)^2)
        # with sigma_x/y the effective size sqrt((sigma_1^2 + sigma_2^2) / 2) of the two beams.
        sigma_x = ((row.betx[0] * nemitt_x / bg_this
                   + opposite['betx'] * nemitt_opposite[0] / bg_opposite) / 2)**0.5
        sigma_y = ((row.bety[0] * nemitt_y / bg_this
                   + opposite['bety'] * nemitt_opposite[1] / bg_opposite) / 2)**0.5
        # Separation of the two beams at the IP (lab frame: x_lab = -x_own, y_lab = y_own)
        _check_separation(row.x[0] + opposite['x'], row.y[0] - opposite['y'], sigma_x, sigma_y)
        theta_x = 0.5 * (row.px[0] - opposite['px'])
        theta_y = 0.5 * (row.py[0] + opposite['py'])
        piwinski_sq = (theta_x * sigma_z / sigma_x)**2 + (theta_y * sigma_z / sigma_y)**2
        sigma_z_lum = sigma_z / math.sqrt(2) / math.sqrt(1 + piwinski_sq)

        # FLUKA samples the collision within an insertion of length L around its centre
        # and expects the particles at IP - L/2: L = +-4 sigma_z_lum, within the pipe
        insertion_length = min(2 * 4 * sigma_z_lum, pipe_length)

        # Bunch of the tracked beam, matched at the IP
        np.random.seed(seed)
        zeta, delta = xp.generate_longitudinal_coordinates(
                num_particles=num_particles, distribution='gaussian', sigma_z=sigma_z,
                line=line, particle_ref=particle_ref)
        if sigma_dpp_opposite is None:
            _, delta_opposite = xp.generate_longitudinal_coordinates(
                    num_particles=10000, distribution='gaussian', sigma_z=sigma_z,
                    line=line if line_opposite is None else line_opposite,
                    particle_ref=ref_opposite)
            sigma_dpp_opposite = float(np.std(delta_opposite))

        if _capacity is None:
            _capacity = num_particles * (400 if A_this > 1 else 20)
        s_ip = twiss['s', ip]
        x_norm, px_norm = xp.generate_2D_gaussian(num_particles)
        y_norm, py_norm = xp.generate_2D_gaussian(num_particles)
        part = line.build_particles(x_norm=x_norm, px_norm=px_norm, y_norm=y_norm,
                                    py_norm=py_norm, zeta=zeta, delta=delta,
                                    nemitt_x=nemitt_x, nemitt_y=nemitt_y, at_element=ip,
                                    match_at_s=s_ip, particle_ref=particle_ref,
                                    _capacity=_capacity)

    finally:
        np.random.set_state(random_state)

    bb_int = {
        'int_type': INTERACTION_TYPES[interaction],
        'theta2': theta2,
        'xs': phi_ir,
        'sigma_p_x2': sigma_px_opposite,
        'sigma_p_y2': sigma_py_opposite,
        'Z': Z_opposite,
        'A': A_opposite,
        'betx': opposite['betx'],
        'bety': opposite['bety'],
        'dx': opposite['dx'],
        'dy': opposite['dy'],
        'alfx': opposite['alfx'],
        'alfy': opposite['alfy'],
        'dpx': opposite['dpx'],
        'dpy': opposite['dpy'],
        'rms_emx': nemitt_opposite[0],
        'rms_emy': nemitt_opposite[1],
        'offset': [opposite['x'], opposite['px'], opposite['y'], opposite['py']],
        'sigma_z': sigma_z_lum * 1e2,                # [cm]
        'insertion_length': insertion_length * 1e2,  # [cm]
        'sigma_dpp': sigma_dpp_opposite
    }

    # FLUKA generates the collision in the rest frame of the opposite beam's nucleus, at
    # ~2 gamma^2 m per nucleon, but initialises its high-energy model only up to the
    # BEAM-card energy. PHYSICS/LIMITS sets the maximum pp CMS momentum, which for
    # colliding beams is the beam momentum per nucleon (+ margin).
    p_n_max = 1.1 * max(particle_ref.p0c[0] / A_this, ref_opposite.p0c[0] / A_opposite) / 1e9
    limits_card = f"PHYSICS   {p_n_max:10.1f}{'':50s}LIMITS"

    pipe = xc.FlukaCollimator(assembly=assembly, length=pipe_length, jaw=0.001)
    engine = xc.fluka.engine
    old_relative_length = engine.relative_length_fortran_array
    engine.relative_length_fortran_array = max(2, _capacity // num_particles)
    try:
        engine.start(elements=pipe, particle_ref=particle_ref, seed=seed, clean=False,
                     verbose=verbose, include_showers=False, return_ions=True,
                     touches=False, bb_int=bb_int, extra_physics_cards=[limits_card])
        # FLUKA only forces the collisions in the insertion of the SOURCE card (index 1)
        if pipe.fluka_id != 1:
            raise RuntimeError(f"The FLUKA insertion of the IP pipe has index {pipe.fluka_id}, "
                             + "but the beam-beam source is set for insertion 1: the "
                             + "particles would not collide.")
        xt.Drift(length=-insertion_length / 2, model='exact').track(part)
        pipe.track(part)
        # Back to the IP on a straight line
        alive = part.state > 0
        if np.any(alive):
            ds = s_ip - part.s[alive]
            if not np.allclose(ds, ds[0]):
                raise RuntimeError("The particles returned by FLUKA are not at the "
                                 + "same s.")
            xt.Drift(length=ds[0], model='exact').track(part)
    finally:
        engine.stop(clean=True)
        engine.relative_length_fortran_array = old_relative_length

    return part


def _resolve_particle_ref(line, particle_ref):
    if particle_ref is None:
        particle_ref = line.particle_ref
    if isinstance(particle_ref, xt.line.LineParticleRef):
        particle_ref = particle_ref._resolved
    if particle_ref is None:
        raise ValueError("The line has no reference particle: provide `particle_ref`.")
    if int(particle_ref.pdg_id[0]) == 0:
        raise ValueError("The reference particle has no PDG id, so the species of the "
                       + "tracked beam is unknown: provide `particle_ref`, e.g. "
                       + "`xt.Particles.reference_from_pdg_id('Pb208', p0c=...)`.")
    return particle_ref


def _reference_opposite(particle_ref, species_opposite):
    # Reference particle of the opposite beam, at the same rigidity as the tracked beam
    if species_opposite is None:
        pdg_id = int(particle_ref.pdg_id[0])
    elif isinstance(species_opposite, Number):
        pdg_id = int(species_opposite)
    else:
        pdg_id = pdg.get_pdg_id_from_name(species_opposite)
    q_opposite = pdg.get_properties_from_pdg_id(pdg_id)[0]
    p0c = particle_ref.p0c[0] / abs(particle_ref.q0) * abs(q_opposite)
    return xt.Particles.reference_from_pdg_id(pdg_id=pdg_id, p0c=p0c)


def _assert_field_free(line, ip, half_length):
    # The particles are moved around the IP on straight lines, so the line must not
    # have any element with a field there.
    tt = line.get_table()
    if ip not in tt.name:
        raise ValueError(f"Element {ip!r} not found in the line.")
    s_ip = tt['s', ip]
    length = tt.s[-1]
    ds = tt.s - s_ip
    if length > 0:
        ds = np.mod(ds + length / 2, length) - length / 2
    s_end = ds + np.append(np.diff(tt.s), 0)
    near = (s_end > -half_length) & (ds < half_length) & (tt.name != '_end_point')
    field_free = np.isin(tt.name, tt.rows.match(element_type=_FIELD_FREE_TYPES).name)
    bad = [f"{nn} ({tt_type})" for nn, tt_type
           in zip(tt.name[near & ~field_free], tt.element_type[near & ~field_free])]
    if bad:
        raise ValueError(f"The line is not field free within {half_length} m of {ip}: "
                       + f"{', '.join(bad)}. The collision products are moved there on "
                       + "straight lines.")


def _check_separation(sep_x, sep_y, sigma_x, sigma_y, limit=0.5):
    # FLUKA places the collision at the position of the tracked particle divided by
    # sqrt(2), around the reference trajectory: it ignores a separation of the beams,
    # while the real collisions are centred between them (and are fewer).
    for plane, sep, sigma in [('x', sep_x, sigma_x), ('y', sep_y, sigma_y)]:
        if abs(sep) > limit * sigma:
            warn(f"The beams are separated by {sep*1e6:.3g} um ({abs(sep)/sigma:.2g} sigma) in "
               + f"{plane} at the IP. FLUKA ignores the separation: the collisions are placed "
               + "around the tracked beam instead of between the two beams.")


def _check_alpha_opposite(opposite):
    # FLUKA (source_pre.f) computes the gamma of the opposite beam as (1 - alpha**2)/beta
    # instead of (1 + alpha**2)/beta, so it samples its angles with a spread that is too
    # small by a factor sqrt((1 - alpha**2)/(1 + alpha**2)) ~ 1 - alpha**2. At the IP
    # alpha is close to zero and the error negligible (1e-6 for alpha = 1e-3).
    for plane in ['x', 'y']:
        alpha = opposite[f'alf{plane}']
        if abs(alpha) >= 1:
            raise ValueError(f"The opposite beam has alf{plane} = {alpha:.3g} at the IP: "
                           + "FLUKA computes its gamma as (1 - alpha**2)/beta, which is "
                           + "not positive. Is the IP at a waist?")
        if abs(alpha) > 0.1:
            error = 1 - ((1 - alpha**2) / (1 + alpha**2))**0.5
            warn(f"The opposite beam has alf{plane} = {alpha:.3g} at the IP: FLUKA "
               + "computes its gamma as (1 - alpha**2)/beta, so its angular spread "
               + f"in {plane} is {100*error:.1f}% too small.")


def _opposite_beam_at_ip(twiss, ip, line_opposite=None):
    # FLUKA expects the optics and closed orbit of the opposite beam in its own frame
    # (s along its motion, x mirrored: a rotation by 180 deg about y), and takes its
    # direction from the orbit angles: (-x', +y', -1) in the frame of the tracked beam.
    keys = ['x', 'px', 'y', 'py', 'betx', 'bety', 'alfx', 'alfy', 'dx', 'dpx', 'dy', 'dpy']
    if line_opposite is not None:
        # Not reversed, also when the line's twiss_default asks for it
        row = line_opposite.twiss(reverse=False).rows[ip]
        return {kk: row[kk][0] for kk in keys}
    # Mirror the tracked beam through the IP, assuming that the two beams are mirror
    # images (LHC design; the crossing angles of the real b1/b2 lines agree within 0.3%
    # at IP1/2/5/8). In its own frame (s -> -s, x -> -x) the opposite beam has x2 = x1,
    # px2 = -px1, y2 = -y1, py2 = py1, and the dispersion transforms like the orbit.
    # Beta and alpha are copied: FLUKA only uses gamma, constant around the IP.
    row = twiss.rows[ip]
    sign = {'x': 1, 'px': -1, 'y': -1, 'py': 1, 'dx': 1, 'dpx': -1, 'dy': -1, 'dpy': 1}
    return {kk: sign.get(kk, 1) * row[kk][0] for kk in keys}
