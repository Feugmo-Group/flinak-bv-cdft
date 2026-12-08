"""Build an Electrolyte from a configs/system/*.yaml species table."""

import numpy as np
from omegaconf import OmegaConf

from ionax.bvddft.params import Electrolyte


def load_electrolyte(path, eps_r=None, species=None, neutralize="F-"):
    """Primitive-model Electrolyte from a system YAML (e.g. flinak_ni20cr.yaml).

    eps_r: override salt.eps_r. species: subset/order of species names (default all).
    neutralize: species whose bulk concentration is adjusted so that
    sum_i Z_i c_i = 0 exactly (rounded tabulated concentrations are not neutral).
    """
    cfg = OmegaConf.load(path)
    sp = cfg.species
    names = list(sp.keys()) if species is None else list(species)
    c = {n: float(sp[n].c_mol_L) for n in names}
    Z = {n: float(sp[n].Z) for n in names}
    if neutralize is not None:
        rest = sum(Z[n] * c[n] for n in names if n != neutralize)
        c[neutralize] = -rest / Z[neutralize]
    return Electrolyte.from_lab_units(
        tuple(names), [float(sp[n].sigma_nm) for n in names], [Z[n] for n in names],
        [c[n] for n in names], [float(sp[n].D_cm2_s) * 1e-4 for n in names],
        T=float(cfg.temperature_K), eps_r=float(cfg.salt.eps_r if eps_r is None else eps_r))
