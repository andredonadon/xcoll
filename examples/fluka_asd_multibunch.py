# copyright ############################### #
# This file is part of the Xcoll package.   #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

# Asynchronous beam dump with many bunches in one run.
#
# The MKD kicker modules are modelled as xt.Exciter elements: each particle receives the kick of the moment it
# actually reaches each module. Time is measured from the start of tracking (reference particle at IP4, turn 0),
# and the kicker rise starts at `t_trigger`. Bunches are placed one bunch slot (24.95 ns) apart, so every bunch
# passing during the rise automatically receives its own (partial) kick, and the flat top on the next turn.
#
# Kicker waveforms (extras/data_asd_phases.csv): kick per MKD module in mrad, one row per bunch slot after the start
# of the rise (row k is the kick seen by bunch k).
#   - `phase_data`  : all 15 modules fire together (asynchronous dump)
#   - `a_data1..15` : pre-fire; column 1 is the module that fires spontaneously, the others are re-triggered later
# Along beam 1 the modules are ordered O, N, ..., A (MKD.O first).
#   - 'sync'     : all modules use `phase_data`
#   - 'aprefire' : MKD.A pre-fires, then B, C, ..., O
#   - 'oprefire' : MKD.O pre-fires, then N, M, ..., A

import time
import numpy as np
import pandas as pd
from pathlib import Path

import xtrack as xt
import xcoll as xc
import xpart as xp


beam          = 1
scenario      = 'oprefire'         # 'sync', 'aprefire' or 'oprefire'
bunches       = np.arange(200)     # bunch slots after the start of the rise; all filled is the worst case
num_per_bunch = 100
sigma_z       = 0.075              # bunch length [m]
trigger_delay = 0                  # start of the rise, in bunch slots after bunch 0 reaches the first module
upsample      = 25                 # waveform resolution: 24.95 ns / 25 ~ 1 ns
momentum      = 6.8e12

start_time = time.time()

path_in  = Path(__file__).parent
path_out = Path.cwd()
(path_out / 'results').mkdir(exist_ok=True)
(path_out / 'plots' / 'lossmaps').mkdir(parents=True, exist_ok=True)


# Kicker waveforms
# ================

df_angles = pd.read_csv(path_in / 'extras' / 'data_asd_phases.csv')
kicker_magnets = [f"mkd.{i}5{'l' if beam == 1 else 'r'}6.b{beam}" for i in "abcdefghijklmno"]
n_mkd = len(kicker_magnets)
# Dump direction: both lines are described in their own beam direction, and the kick must go towards the TCDQ jaw
# (+x, side 'left' in the CollDB) for both beams: sign -1 (checked below)
sign = -1
if scenario == 'sync':
    phase_data = df_angles['phase_data'].dropna().values
    waveforms = {mkd: phase_data for mkd in kicker_magnets}
elif scenario == 'aprefire':
    waveforms = {mkd: df_angles[f'a_data{i+1}'].values for i, mkd in enumerate(kicker_magnets)}
elif scenario == 'oprefire':
    waveforms = {mkd: df_angles[f'a_data{n_mkd-i}'].values for i, mkd in enumerate(kicker_magnets)}
else:
    raise ValueError(f"Unknown scenario {scenario}!")


# Line and kickers
# ================

env = xt.load(path_in / 'machines' / f'lhc_run3_b{beam}.json')
line = env[f'lhcb{beam}']
line.particle_ref = xt.Particles('proton', p0c=momentum)

frev   = 1 / line.twiss().T_rev0
beta_c = line.particle_ref.beta0[0] * 299792458.
f_slot = 3564 * frev                 # bunch-slot frequency
slot_length = beta_c / f_slot        # bunch spacing in zeta [m]

# Time at which the reference particle reaches each module in the first turn
s_ip4 = line.get_s_position('ip4')
s_mkd = {mkd: line.get_s_position(mkd) for mkd in kicker_magnets}
first_mkd = min(kicker_magnets, key=s_mkd.get)
t_arrival = {mkd: (s_mkd[mkd] - s_ip4) / beta_c for mkd in kicker_magnets}
t_trigger = t_arrival[first_mkd] + trigger_delay / f_slot

# Each module becomes an Exciter. Row k of its waveform is the kick seen by bunch k, so the rise of each module
# starts when bunch 0 reaches it. The waveform is shifted to the global clock and resampled at ~1 ns.
num_samples = int((trigger_delay + 3 * 3564 + 50) * upsample)     # covers the rise and two turns of flat top
for mkd in kicker_magnets:
    t_start = t_trigger + (s_mkd[mkd] - s_mkd[first_mkd]) / beta_c
    # Sample j covers [j, j+1)/fs (the exciter rounds down): give it the waveform at the middle of that interval
    rows = (np.arange(num_samples) + 0.5) / upsample - (t_start - t_arrival[mkd]) * f_slot
    wf = waveforms[mkd]
    samples = np.interp(rows, np.arange(len(wf)), wf, left=0., right=wf[-1])
    exciter = xt.Exciter(knl=[0.], samples=samples, sampling_frequency=upsample * f_slot,
                         frev=frev, start_turn=0)
    # Right after the (thin) MKD, so that the MKD aperture is also the one of the exciter
    line.insert(f'{mkd}_exciter', obj=exciter, at=0, from_=mkd, from_anchor='end')
    line[mkd].knl[0] = 0

# Check the dump direction: a small kick with this sign must move a particle on the closed orbit towards the TCDQ jaw
tcdq = f"tcdqa.a4{'r' if beam == 1 else 'l'}6.b{beam}"
for mkd in kicker_magnets:
    line[mkd].knl[0] = sign * 1e-6
line.build_tracker()
p_check = line.build_particles(x=0., px=0.)
line.track(p_check, ele_start='ip4', ele_stop=tcdq)
line.discard_tracker()
for mkd in kicker_magnets:
    line[mkd].knl[0] = 0
if not p_check.x[0] > 0:
    raise ValueError(f"The MKD kick (sign {sign}) does not go towards the TCDQ jaw (+x) for B{beam}!")


# Collimators
# ===========

colldb = xc.CollimatorDatabase.from_yaml(path_in / 'colldbs' / 'lhc_run3.yaml', beam=beam)
colldb.install_fluka_collimators(line=line, verbose=True)

print('\nAperture model check after introducing collimators:')
df_with_coll = line.check_aperture()
assert not np.any(df_with_coll.has_aperture_problem)

xc.fluka.engine.particle_ref = line.particle_ref
line.build_tracker()
line.xcoll.collimators.assign_optics()
xc.fluka.engine.start(line=line, cwd='run_fluka_temp', clean=False, verbose=True)


# Bunches
# =======

num_particles = len(bunches) * num_per_bunch
x_norm, px_norm = xp.generate_2D_gaussian(num_particles)
y_norm, py_norm = xp.generate_2D_gaussian(num_particles)
tw = line.twiss()
zeta, delta = xp.generate_longitudinal_coordinates(line=line, num_particles=num_particles,
                                                   distribution='gaussian', sigma_z=sigma_z,
                                                   particle_ref=line.particle_ref)
part = line.build_particles(x_norm=x_norm, px_norm=px_norm, y_norm=y_norm, py_norm=py_norm,
                            zeta=zeta + tw['zeta', 'ip4'], delta=delta + tw['delta', 'ip4'],
                            nemitt_x=2.5e-6, nemitt_y=2.5e-6, at_element='ip4',
                            _capacity=3*num_particles)
part.start_tracking_at_element = -1

# Shift each bunch to its slot after building the particles (the 6D matching would couple the offset into x and y).
# A slot is exactly 10 RF wavelengths, so every bunch stays on the centre of its own bucket.
bunch_of_particle = np.repeat(bunches, num_per_bunch)
part.zeta[:num_particles] -= bunch_of_particle * slot_length


# Track
# =====

for mkd in kicker_magnets:
    line[f'{mkd}_exciter'].knl[0] = sign * 1e-3      # waveforms are in mrad

line.xcoll.scattering.enable()
line.track(part, num_turns=2, time=True, with_progress=1, ele_start='ip4', ele_stop='ip4')
line.xcoll.scattering.disable()

xc.fluka.engine.stop(clean=True)

print(f"Tracked {len(bunches)} bunches x {num_per_bunch} particles ({scenario}) "
      f"in {line.time_last_track:.1f}s.")


# Loss map
# ========

line_is_reversed = True if f'{beam}' == '2' else False
ThisLM = xc.LossMap(line, line_is_reversed=line_is_reversed, part=part)
ThisLM.to_json(file=path_out / 'results' / f'lossmap_fluka_ASD_multibunch_B{beam}_{scenario}.json')
ThisLM.save_summary(file=path_out / 'results' / f'coll_summary_fluka_ASD_multibunch_B{beam}_{scenario}.out')
print(ThisLM.summary)

print(f"Total calculation time {time.time()-start_time}s")

ThisLM.plot(savefig=path_out / 'plots' / 'lossmaps' / f'lossmap_fluka_ASD_multibunch_B{beam}_{scenario}.pdf',
            zoom='betatron')
