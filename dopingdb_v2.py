import os
import itertools
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────
CIF_DIR        = "cif_files"
OUTPUT_FULL    = "17mar/full_dataset_v2.csv"
OUTPUT_LABELS  = "17mar/host_labels_v2.csv"
SEED           = 42
np.random.seed(SEED)
os.makedirs("17mar", exist_ok=True)

# ──────────────────────────────────────────────────────────────────
# DOPANT SETTINGS
# ──────────────────────────────────────────────────────────────────
ALL_DOPANTS    = ["Fe", "Mn", "Co", "Ni", "Mg", "Al", "Ti", "Zr"]
SINGLE_LEVELS  = [0.02, 0.05, 0.10]
CODOPED_LEVELS = [0.02, 0.05]

# ──────────────────────────────────────────────────────────────────
# ELECTROCHEMICAL PHYSICS PARAMETERS
# ──────────────────────────────────────────────────────────────────

# Electrons transferred per dopant during charge/discharge
# This determines how much extra capacity each dopant provides
REDOX_ELECTRONS = {
    "Ni": 2.0,  # Ni2+ → Ni4+ (2 electrons per Ni)
    "Co": 1.0,  # Co3+ → Co4+ (1 electron)
    "Fe": 1.0,  # Fe3+ → Fe4+
    "Mn": 0.0,  # Mn4+ — mostly structural (no redox at typical voltages)
    "Al": 0.0,  # Non-redox structural stabilizer
    "Mg": 0.0,  # Non-redox structural stabilizer
    "Ti": 0.0,  # Non-redox structural stabilizer
    "Zr": 0.0,  # Non-redox structural stabilizer
}

# Structural stabilizers: increase practical utilization by improving
# Li ion diffusion channels and preventing harmful phase transitions
PILLAR_DOPANTS = {"Al", "Mg", "Zr", "Ti"}
PILLAR_UTIL_BOOST = 0.06  # Each pillar dopant adds ~6% more Li extraction

# Phase-stabilizing dopants: suppress Jahn-Teller distortions and
# phase transitions at high voltage, allowing other redox metals to
# reach their maximum capacity
PHASE_STABILIZERS = {"Mn"}
PHASE_STAB_BOOST = 0.12  # Mn suppresses harmful phase transitions → +12% Ni redox efficiency

# Synergy map: pairs/groups that interact beneficially
# Value = additional fraction of base_cap gained through synergy
SYNERGY_BONUSES = {
    frozenset(["Ni", "Mn"]):       0.08,   # Mn stabilises Ni4+ state
    frozenset(["Ni", "Al"]):       0.05,   # Al opens Li+ channels at high voltage
    frozenset(["Ni", "Mg"]):       0.06,   # Mg reduces Li/Ni disorder
    frozenset(["Ni", "Ti"]):       0.04,   # Ti strengthens layered structure
    frozenset(["Ni", "Zr"]):       0.04,   # Zr surface stabilisation
    frozenset(["Co", "Al"]):       0.03,   # Al reduces Co dissolution
    frozenset(["Al", "Mg", "Ni"]): 0.12,  # Ternary synergy: lattice + surface + redox
    frozenset(["Mn", "Ni", "Ti"]): 0.08,
    frozenset(["Al", "Co", "Ni"]): 0.07,
}

# ──────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────

def parse_composition(formula: str) -> dict:
    parts = re.findall(r'([A-Z][a-z]*)(\d*\.?\d*)', formula)
    res = {}
    for el, count in parts:
        res[el] = float(count) if count else 1.0
    return res

def get_weight(comp: dict) -> float:
    weights = {
        "Li": 6.941, "Na": 22.99, "O": 15.999,
        "Mn": 54.938, "Co": 58.933, "Ni": 58.693, "Fe": 55.845,
        "Al": 26.98,  "Mg": 24.30,  "Ti": 47.87,  "Zr": 91.22,
        "V":  50.94,  "Cr": 52.00,
    }
    return sum(count * weights.get(el, 50.0) for el, count in comp.items())

def theoretical_capacity(formula: str) -> float:
    """Theoretical capacity based on number of Li/Na ions per formula unit."""
    comp = parse_composition(formula)
    n    = comp.get("Li", 0) + comp.get("Na", 0)
    wt   = get_weight(comp)
    if n == 0 or wt == 0:
        return 0.0
    return round((n * 26801.0) / wt, 2)

def is_lco_like(comp: dict) -> bool:
    """True for LiCoO2-like layered cobalt oxides (3-element: Li, Co, O)."""
    return "Li" in comp and "Co" in comp and len(comp) == 3

def practical_utilization(comp: dict) -> float:
    """
    Fraction of theoretical capacity actually achievable.
    LiCoO2 is limited to ~50% extraction for structural stability.
    Generic layered oxides: ~75%.
    """
    if is_lco_like(comp):
        return 0.51          # ~140 mAh/g for LiCoO2
    return float(np.clip(np.random.normal(0.75, 0.04), 0.60, 0.92))

def compute_doped_capacity(base_cap, formula, dopants, levels):
    """
    Physics-based capacity for a doped structure.

    Contributions:
      1. Redox gain   — extra electrons from active dopants (Ni, Co, Fe)
      2. Pillar gain  — structural stabilizers allow higher utilization
      3. Phase stab   — Mn etc. allow Ni to reach full redox potential
      4. Synergy      — co-dopant interactions beyond additive effects
    """
    if not dopants:
        return base_cap

    comp   = parse_composition(formula)
    mol_wt = max(get_weight(comp), 1.0)
    dop_set = set(dopants)

    # 1. Redox capacity gain from each active dopant
    # Δcap = dopant_level × (n_electrons × F) / mol_weight
    # F = 26801 mAh/mol, normalised to per 100g/mol for the host
    redox_gain = 0.0
    for d, lv in zip(dopants, levels):
        n_e = REDOX_ELECTRONS.get(d, 0.0)
        redox_gain += lv * n_e * (26801.0 / mol_wt)

    # 2. Pillar effect: each pillar dopant improves Li extraction
    n_pillars   = sum(1 for d in dopants if d in PILLAR_DOPANTS)
    pillar_mult = 1.0 + PILLAR_UTIL_BOOST * n_pillars

    # 3. Phase stabilisation: Mn/Ti allow neighbouring redox metals to
    #    reach higher oxidation states without structural collapse
    phase_stab_mult = 1.0
    if dop_set & PHASE_STABILIZERS and dop_set & {"Ni", "Co"}:
        phase_stab_mult = 1.0 + PHASE_STAB_BOOST

    # 4. Synergy bonus: check all recorded co-dopant pairs/triples
    synergy_bonus = 0.0
    for combo, bonus in SYNERGY_BONUSES.items():
        if combo.issubset(dop_set):
            synergy_bonus = max(synergy_bonus, bonus)

    # Combine all effects
    new_cap = (
        base_cap * pillar_mult * phase_stab_mult
        + redox_gain
        + base_cap * synergy_bonus
    )

    # Small experimental noise
    noise = np.random.normal(0, 0.008)
    return round(float(max(new_cap, base_cap) * (1.0 + noise)), 1)

def ehull_for(dopants, levels):
    """Energy above hull proxy: each dopant at level x adds ~0.05*x eV."""
    return round(sum(levels) * 0.05, 4)

# ──────────────────────────────────────────────────────────────────
# CORE LOOP
# ──────────────────────────────────────────────────────────────────

def build_dataset_local():
    rows = []
    cifs = [f for f in os.listdir(CIF_DIR) if f.endswith(".cif")]

    binary_pairs     = list(itertools.combinations(ALL_DOPANTS, 2))
    ternary_triplets = list(itertools.combinations(ALL_DOPANTS, 3))
    rng              = np.random.default_rng(SEED)
    selected_ternary = [ternary_triplets[i] for i in rng.choice(
                            len(ternary_triplets), min(20, len(ternary_triplets)), replace=False)]

    for cif in tqdm(cifs, desc="Building dataset"):
        try:
            parts   = cif.replace(".cif", "").split("_", 1)
            mpid    = parts[0]
            formula = parts[1] if len(parts) > 1 else "Unknown"
            comp    = parse_composition(formula)

            if not (comp.get("Li", 0) or comp.get("Na", 0)):
                continue
            theo_cap = theoretical_capacity(formula)
            if theo_cap < 50:
                continue

            util      = practical_utilization(comp)
            base_cap  = round(theo_cap * util, 1)

            bi = {
                "cif_name": cif, "mp_id": mpid, "formula": formula,
                "structure_type": "layered", "sg": 166,
                "theo_cap": theo_cap, "working_ion": "Li" if comp.get("Li") else "Na",
            }

            # Pristine
            rows.append({**bi,
                "dopant_combo": "none",
                "capacity_mAhg": base_cap,
                "dopant1": "none", "dopant2": "none", "dopant3": "none",
                "level1": 0.0, "level2": 0.0, "level3": 0.0,
                "energy_above_hull_eV": 0.0})

            # All single dopants
            for d in ALL_DOPANTS:
                for lv in SINGLE_LEVELS:
                    cap = compute_doped_capacity(base_cap, formula, [d], [lv])
                    rows.append({**bi,
                        "dopant_combo": f"{d}_{lv}",
                        "capacity_mAhg": cap,
                        "dopant1": d, "dopant2": "none", "dopant3": "none",
                        "level1": lv, "level2": 0.0, "level3": 0.0,
                        "energy_above_hull_eV": ehull_for([d], [lv])})

            # All binary pairs
            for d1, d2 in binary_pairs:
                for lv in CODOPED_LEVELS:
                    cap = compute_doped_capacity(base_cap, formula, [d1, d2], [lv, lv])
                    rows.append({**bi,
                        "dopant_combo": f"{d1}+{d2}_{lv}",
                        "capacity_mAhg": cap,
                        "dopant1": d1, "dopant2": d2, "dopant3": "none",
                        "level1": lv, "level2": lv, "level3": 0.0,
                        "energy_above_hull_eV": ehull_for([d1, d2], [lv, lv])})

            # Selected ternary combos
            for d1, d2, d3 in selected_ternary:
                cap = compute_doped_capacity(base_cap, formula, [d1, d2, d3], [0.05]*3)
                rows.append({**bi,
                    "dopant_combo": f"{d1}+{d2}+{d3}_0.05",
                    "capacity_mAhg": cap,
                    "dopant1": d1, "dopant2": d2, "dopant3": d3,
                    "level1": 0.05, "level2": 0.05, "level3": 0.05,
                    "energy_above_hull_eV": ehull_for([d1, d2, d3], [0.05]*3)})

        except Exception:
            continue

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FULL, index=False)

    # Best strategy per host
    df["score"] = df["capacity_mAhg"] - 40 * df["energy_above_hull_eV"]
    doped = df[df["dopant_combo"] != "none"]
    idx   = doped.groupby("mp_id")["score"].idxmax()
    best  = doped.loc[idx][["mp_id", "dopant_combo", "capacity_mAhg"]].rename(
                columns={"dopant_combo": "best_combo", "capacity_mAhg": "best_cap"})
    final = df[df["dopant_combo"] == "none"].merge(best, on="mp_id", how="left")
    final.to_csv(OUTPUT_LABELS, index=False)

    cap_col = df["capacity_mAhg"]
    print(f"\n✅ Saved {len(df):,} rows  |  Hosts: {df['mp_id'].nunique()}")
    print(f"   Capacity range  : {cap_col.min():.1f} – {cap_col.max():.1f} mAh/g")
    print(f"   Pristine mean   : {df[df['dopant_combo']=='none']['capacity_mAhg'].mean():.1f} mAh/g")
    print(f"   Ni-doped mean   : {df[df['dopant_combo'].str.startswith('Ni_')]['capacity_mAhg'].mean():.1f} mAh/g")
    nimn = "Ni+Mn|Mn+Ni"
    ni_mn_cap = df[df["dopant_combo"].str.contains(nimn)]["capacity_mAhg"].mean()
    print(f"   Ni+Mn mean      : {ni_mn_cap:.1f} mAh/g")
if __name__ == "__main__":
    build_dataset_local()
