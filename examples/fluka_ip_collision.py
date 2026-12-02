# copyright ############################### #
# This file is part of the Xcoll package.   #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

import xtrack as xt
import xcoll as xc
from xtrack.particles import pdg


path_in = Path(__file__).parent
path_out = Path.cwd()

beam = 1
ip = 'ip1'
species = 'Pb208'             # tracked beam: name ('proton', 'Pb208', 'O16', ...) or PDG ID (2212, 1000822080, ...)
species_opposite = 'Pb208'    # opposite beam, same format; can differ (p-Pb, Pb-p)
energy_per_charge = 6.8e12    # p0c per unit charge [eV], same rigidity for both beams
interaction = 'inelastic'     # 'inelastic', 'elastic', 'emd'
num_particles = 100
sigma_z = 8e-2
seed = 5656565
dump = False


start_time = time.time()

# Path to inputs
path_out.mkdir(exist_ok=True)

line = xt.load(path_in / 'machines' / f'levelling.23_b{beam}.json')
# Counter-rotating beam (in its own frame), for the optics and orbit of the opposite beam at the IP.
# Set to None to mirror the tracked beam instead (assumes the beams are mirror images).
line_opposite = xt.load(path_in / 'machines' / f'levelling.23_b{3 - beam}.json')
colldb = xc.CollimatorDatabase.from_yaml(path_in / "colldbs" / 'levelling.23.yaml', beam=beam)
line.build_tracker()

# Reference particle of the tracked beam, at the chosen rigidity
q = pdg.get_properties_from_pdg_id(pdg.get_pdg_id_from_name(species))[0]
particle_ref = xt.Particles.reference_from_pdg_id(pdg_id=species, p0c=energy_per_charge*q)

# Every particle of a matched bunch at the IP collides once with the opposite beam
# in FLUKA; the products (and the surviving primaries) are returned at the IP
part = xc.generate_fluka_ip_collision(line, ip, num_particles, particle_ref=particle_ref,
                                      species_opposite=species_opposite, interaction=interaction,
                                      nemitt_x=colldb.nemitt_x, nemitt_y=colldb.nemitt_y,
                                      sigma_z=sigma_z, line_opposite=line_opposite,
                                      seed=seed, verbose=True)
print(f"Total calculation time {time.time()-start_time}s")

part_alive = part.filter(part.state == 1)
values, counts = np.unique(part_alive.pdg_id, return_counts=True)

# Bar chart with string labels
labels = [str(v) for v in values]

plt.figure(figsize=(6,4))
plt.yscale('log')
plt.bar(labels, counts, color='skyblue', edgecolor='black')
plt.xlabel('Particles')
plt.ylabel('Counts')
plt.tight_layout()
plt.xticks(rotation=90)
plt.show()

if dump:
    import pickle
    part_pkl_init = path_out / 'part_init.pkl'
    part_dpp_cut_init = part.filter(part.pdg_id != -999999999)
    with open(part_pkl_init, 'wb') as fid_out:
        pickle.dump(part_dpp_cut_init.to_dict(), fid_out)
