"""
Step 1: Dataset Preparation
============================
Loads full_dataset.csv, validates CIF file availability,
computes structural descriptors from CIF files using pymatgen,
and saves a processed dataset ready for M3GNet training.

Run:
    python 1_prepare_dataset.py --cif_dir cif_files/ --csv data/full_dataset.csv
"""

import os
import argparse
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Dopant encoding ────────────────────────────────────────────────────────────
# All dopants seen in dataset. 'none' = undoped baseline.
DOPANT_LIST = ["none", "Al", "Co", "Fe", "Mg", "Mn", "Ni", "Ti", "Zr"]
DOPANT_TO_IDX = {d: i for i, d in enumerate(DOPANT_LIST)}


def load_structure(cif_path: str):
    """Parse a CIF file into a pymatgen Structure."""
    from pymatgen.core import Structure
    return Structure.from_file(cif_path)


def structure_to_graph(structure, dopant: str, doping_level: float):
    """
    Convert a pymatgen Structure + dopant info → (graph, node_features).

    M3GNet / matgl expects a list of pymatgen Structures.
    We embed dopant identity and concentration as global state
    (passed separately as graph-level attributes).

    Returns
    -------
    structure : pymatgen.Structure  (unchanged, used by matgl graph converter)
    global_attrs : np.ndarray of shape (10,)
        [dopant_one_hot (9 dims), doping_level (1 dim)]
    """
    dopant_oh = np.zeros(len(DOPANT_LIST), dtype=np.float32)
    dopant_oh[DOPANT_TO_IDX.get(dopant, 0)] = 1.0
    global_attrs = np.append(dopant_oh, doping_level).astype(np.float32)
    return structure, global_attrs


def compute_scalar_features(structure) -> dict:
    """
    Lightweight per-structure scalar descriptors used as auxiliary features
    and for sanity checks. Does NOT replace the M3GNet graph embeddings.
    """
    from pymatgen.core import Structure
    comp = structure.composition
    return {
        "volume_A3": structure.volume,
        "density_g_cm3": structure.density,
        "n_sites": len(structure),
        "spacegroup_number": structure.get_space_group_info()[1],
    }


def build_processed_dataframe(csv_path: str, cif_dir: str, max_rows: int = None) -> pd.DataFrame:
    """
    Main routine: merge CSV metadata with CIF-derived features.

    Returns a DataFrame with columns:
        cif_path, dopant, doping_level, capacity_mAhg,
        energy_above_hull_eV, dopant_idx, [scalar features...]
    Missing CIF files are skipped with a warning.
    """
    df = pd.read_csv(csv_path)
    if max_rows:
        df = df.head(max_rows)

    log.info(f"Loaded CSV: {len(df)} rows, {df['cif_name'].nunique()} unique CIF files")

    records = []
    missing = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
        cif_path = Path(cif_dir) / row["cif_name"]
        if not cif_path.exists():
            missing += 1
            continue

        record = {
            "cif_path": str(cif_path),
            "cif_name": row["cif_name"],
            "mp_id": row["mp_id"],
            "formula": row["formula"],
            "dopant": row["dopant"],
            "doping_level": float(row["doping_level"]),
            "dopant_idx": DOPANT_TO_IDX.get(row["dopant"], 0),
            "capacity_mAhg": float(row["capacity_mAhg"]),
            "energy_above_hull_eV": float(row["energy_above_hull_eV"]),
            "structure_type": row["structure_type"],
            # Pre-computed scalars from CSV (used as auxiliary input)
            "volume_A3": float(row["volume_A3"]),
            "density_g_cm3": float(row["density_g_cm3"]),
            "n_sites": int(row["n_sites"]),
            "spacegroup_number": int(row["spacegroup_number"]),
            "theoretical_capacity_mAhg": float(row["theoretical_capacity_mAhg"]),
        }
        records.append(record)

    if missing:
        log.warning(f"{missing}/{len(df)} rows skipped — CIF files not found in {cif_dir}")

    processed = pd.DataFrame(records)
    log.info(f"Processed dataset: {len(processed)} rows")
    return processed


def main():
    parser = argparse.ArgumentParser(description="Prepare M3GNet training dataset")
    parser.add_argument("--csv", default="data/full_dataset.csv")
    parser.add_argument("--cif_dir", default="cif_files/")
    parser.add_argument("--out", default="data/processed_dataset.csv")
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Limit rows for quick dev runs")
    args = parser.parse_args()

    processed = build_processed_dataframe(args.csv, args.cif_dir, args.max_rows)
    processed.to_csv(args.out, index=False)
    log.info(f"Saved → {args.out}")

    # Summary stats
    print("\n── Dataset Summary ──────────────────────────────────")
    print(f"  Rows:           {len(processed):,}")
    print(f"  Unique CIFs:    {processed['cif_name'].nunique()}")
    print(f"  Dopants:        {sorted(processed['dopant'].unique())}")
    print(f"  Capacity range: {processed['capacity_mAhg'].min():.1f} – "
          f"{processed['capacity_mAhg'].max():.1f} mAh/g")
    print(f"  E_hull range:   {processed['energy_above_hull_eV'].min():.4f} – "
          f"{processed['energy_above_hull_eV'].max():.4f} eV")
    print("─────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
