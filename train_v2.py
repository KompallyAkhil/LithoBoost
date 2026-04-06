"""
M3GNet Multi-Dopant Predictor — Training Script (v2)
=====================================================
Trains on full_dataset_v2.csv for prediction of:
  - capacity_mAhg      (regression)
  - energy_above_hull_eV (regression)
 
# python3 train_v2.py --csv 17mar/full_dataset_v2.csv --cif_dir 17mar/cif_files/ --epochs 100 --batch_size 32 --accum_steps 2 --w_ehull 1.0 --lr 1e-3 --patience 20 --num_workers 8 --out models_v2/

Supports single, dual, and ternary dopant combinations.
ALL dopants, levels, and structural features are inferred from the CSV at
runtime — nothing is hardcoded.

Training:
    python3 train_v2.py \\
        --csv 17mar/full_dataset_v2.csv \\
        --cif_dir 17mar/cif_files/ \\
        --epochs 100 --batch_size 16 --lr 1e-3 \\
        --out models_v2/

Prediction (sweep all combos for a new CIF, rank by score):
    python train_v2.py --predict \\
        --cif CoLiO2.cif \\
        --models_dir models_v2/ \\
        --topk 10
"""

import os, sys, argparse, json, logging, random, warnings, itertools
from pathlib import Path
from functools import partial
from types import ModuleType

# ── Compatibility shim: mock torchdata.datapipes if missing (DGL graphbolt) ──
try:
    import torchdata.datapipes  # noqa: F401
except ModuleNotFoundError:
    def _make_mod(name):
        m = ModuleType(name); sys.modules[name] = m; return m
    _td   = _make_mod("torchdata")
    _tdp  = _make_mod("torchdata.datapipes")
    _tdpi = _make_mod("torchdata.datapipes.iter")
    _td.datapipes = _tdp;  _tdp.iter = _tdpi
    class _IterDataPipe: pass
    _tdpi.IterDataPipe = _IterDataPipe
# ─────────────────────────────────────────────────────────────────────────────

os.environ["MATGL_DEFAULT_BACKEND"] = "DGL"
import matgl
warnings.filterwarnings("ignore")

import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ══════════════════════════════════════════════════════════════════
# LOG-STANDARD SCALER  (drop-in for ehull's tiny 0–0.0075 eV range)
# ══════════════════════════════════════════════════════════════════

class LogStandardScaler:
    """
    Applies  log(x + eps)  before StandardScaler.fit/transform.
    This expands the extremely narrow ehull distribution
    (std ≈ 0.002 eV) into a numerically friendly range so the
    model can actually learn it.

    The API is identical to sklearn.StandardScaler so joblib
    save/load and all inverse_transform() calls work unchanged.
    """
    def __init__(self, eps: float = 1e-6):
        self.eps     = eps
        self._scaler = StandardScaler()

    def fit(self, X: np.ndarray) -> "LogStandardScaler":
        self._scaler.fit(np.log(np.clip(X, 0, None) + self.eps))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._scaler.transform(np.log(np.clip(X, 0, None) + self.eps))

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        log_vals = self._scaler.inverse_transform(X)
        return np.exp(log_vals) - self.eps

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ══════════════════════════════════════════════════════════════════
# UTILITIES — derived dynamically from CSV
# ══════════════════════════════════════════════════════════════════

def build_dopant_vocab(df: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    """
    Infer the full set of dopants from the dopant1/dopant2/dopant3 columns ONLY.
    Columns like 'dopant_combo' are intentionally excluded via the numeric-suffix filter.
    Returns a sorted list and an index mapping.
    """
    dopant_cols = [c for c in df.columns if re.fullmatch(r"dopant\d+", c)]
    vals = set()
    for col in dopant_cols:
        vals.update(df[col].dropna().astype(str).unique())
    vals.discard("none")
    vals.discard("")
    vals.discard("nan")
    all_dopants = sorted(vals)
    dopant_to_idx = {d: i for i, d in enumerate(all_dopants)}
    return all_dopants, dopant_to_idx


def build_level_vocab(df: pd.DataFrame) -> list[float]:
    """
    Infer all unique non-zero doping levels from level1/level2/level3 columns ONLY.
    Returns a sorted list of floats.
    """
    level_cols = [c for c in df.columns if re.fullmatch(r"level\d+", c)]
    vals = set()
    for col in level_cols:
        vals.update(df[col].dropna().unique())
    vals = {float(v) for v in vals if float(v) != 0.0}
    return sorted(vals)


def encode_dopants(dopant_names: list[str], dopant_levels: list[float],
                   all_dopants: list[str], dopant_to_idx: dict[str, int]):
    """
    Multi-hot presence + per-dopant level vector, both length N_DOPANTS.
    Works for single, dual, ternary — any combination.
    """
    n = len(all_dopants)
    mh = np.zeros(n, dtype=np.float32)
    lv = np.zeros(n, dtype=np.float32)
    for d, l in zip(dopant_names, dopant_levels):
        if d and d not in ("none", "") and d in dopant_to_idx:
            idx     = dopant_to_idx[d]
            mh[idx] = 1.0
            lv[idx] = float(l)
    return mh, lv


# ══════════════════════════════════════════════════════════════════
# 1. DATASET
# ══════════════════════════════════════════════════════════════════

class MultiDopantDataset(Dataset):
    def __init__(self, df: pd.DataFrame,
                 all_dopants: list[str],
                 dopant_to_idx: dict[str, int],
                 cif_dir: str,
                 scaler_cap=None,
                 scaler_ehull=None,
                 fit_scalers: bool = False):
        self.df            = df.reset_index(drop=True)
        self.cif_dir       = cif_dir
        self.all_dopants   = all_dopants
        self.dopant_to_idx = dopant_to_idx

        # detect dopant/level columns dynamically
        self.d_cols = sorted([c for c in df.columns if re.fullmatch(r"dopant\d+", c)])
        self.l_cols = sorted([c for c in df.columns if re.fullmatch(r"level\d+",  c)])

        cap   = df["capacity_mAhg"].values.reshape(-1, 1)
        ehull = df["energy_above_hull_eV"].values.reshape(-1, 1)

        if fit_scalers:
            self.scaler_cap   = StandardScaler().fit(cap)
            # LogStandardScaler: log(ehull+1e-6) before scaling
            # spreads the tiny 0–0.0075 eV range so the head can learn
            self.scaler_ehull = LogStandardScaler().fit(ehull)
        else:
            self.scaler_cap   = scaler_cap
            self.scaler_ehull = scaler_ehull

        self.cap_scaled   = self.scaler_cap.transform(cap).flatten()
        self.ehull_scaled = self.scaler_ehull.transform(ehull).flatten()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        d_names  = [str(row.get(c, "none")) for c in self.d_cols]
        d_levels = [float(row.get(c, 0.0))  for c in self.l_cols]

        mh, lv = encode_dopants(d_names, d_levels, self.all_dopants, self.dopant_to_idx)

        return {
            "cif_path":    os.path.join(self.cif_dir, row["cif_name"]),
            "multihot":    mh,
            "dop_levels":  lv,
            "volume":      float(row.get("volume_A3", 0.0)),
            "density":     float(row.get("density_g_cm3", 0.0)),
            "n_sites":     float(row.get("n_sites", 0.0)),
            "spacegroup":  float(row.get("sg", row.get("spacegroup_number", 0.0))),
            "cap_scaled":  float(self.cap_scaled[idx]),
            "ehull_scaled":float(self.ehull_scaled[idx]),
        }


def collate_fn(batch, graph_converter, cache_dir="graphs_cache"):
    import dgl
    from pymatgen.core import Structure
    os.makedirs(cache_dir, exist_ok=True)

    graphs, state_attrs, lattices               = [], [], []
    multihots, dop_levels                       = [], []
    aux_feats, cap_targets, ehull_targets       = [], [], []

    for item in batch:
        cif_path   = item["cif_path"]
        cif_name   = os.path.basename(cif_path)
        cache_path = os.path.join(cache_dir, cif_name + ".bin")

        if os.path.exists(cache_path):
            gs, labels = dgl.load_graphs(cache_path)
            g          = gs[0]
            sa         = labels["state_attr"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                struct = Structure.from_file(cif_path)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                struct = Structure.from_file(cif_path)
            g, sa, _ = graph_converter.get_graph(struct)
            dgl.save_graphs(cache_path, [g], {"state_attr": sa})

        lat = torch.tensor(np.array(struct.lattice.matrix), dtype=torch.float32)

        graphs.append(g)
        state_attrs.append(sa)
        lattices.append(lat)
        multihots.append(item["multihot"])
        dop_levels.append(item["dop_levels"])
        aux_feats.append([item["volume"], item["density"],
                          item["n_sites"],   item["spacegroup"]])
        cap_targets.append(item["cap_scaled"])
        ehull_targets.append(item["ehull_scaled"])

    return {
        "graphs":       graphs,
        "state_attrs":  state_attrs,
        "lattices":     torch.stack(lattices),
        "multihot":     torch.tensor(np.stack(multihots),    dtype=torch.float32),
        "dop_levels":   torch.tensor(np.stack(dop_levels),   dtype=torch.float32),
        "aux_feats":    torch.tensor(aux_feats,               dtype=torch.float32),
        "cap_target":   torch.tensor(cap_targets,             dtype=torch.float32),
        "ehull_target": torch.tensor(ehull_targets,           dtype=torch.float32),
    }


# ══════════════════════════════════════════════════════════════════
# 2. MODEL
# ══════════════════════════════════════════════════════════════════

class M3GNetMultiDopantPredictor(nn.Module):
    """
    Input representation:
      graph_feat   : M3GNet energy → Linear(1, 64)                   [64-d]
      dopant_feat  : [multihot(N) | levels(N)] → MLP                 [64-d]
      synergy_feat : pairwise products of multihot (N*(N-1)/2) → MLP [32-d]
      aux_feats    : [volume, density, n_sites, spacegroup]           [4-d]

    N = number of unique dopants (inferred at runtime from CSV).
    Trunk: concat → MLP(256→128→64) → two regression heads
    """

    def __init__(self, m3gnet_potential, n_dopants: int, aux_dim: int = 4,
                 hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.potential  = m3gnet_potential
        self.n_dopants  = n_dopants

        self.energy_proj = nn.Linear(1, 64)

        self.dopant_mlp = nn.Sequential(
            nn.Linear(n_dopants * 2, 64),
            nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.GELU(),
        )

        n_pairs = n_dopants * (n_dopants - 1) // 2
        self.synergy_mlp = nn.Sequential(
            nn.Linear(n_pairs, 64), nn.GELU(),
            nn.Linear(64, 32),      nn.GELU(),
        )

        trunk_in = 64 + 64 + 32 + aux_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(128, 64),         nn.GELU(),
        )
        self.head_cap   = nn.Linear(64, 1)
        self.head_ehull = nn.Linear(64, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _pairwise(self, mh: torch.Tensor) -> torch.Tensor:
        pairs = [mh[:, i] * mh[:, j]
                 for i in range(self.n_dopants)
                 for j in range(i + 1, self.n_dopants)]
        return torch.stack(pairs, dim=1)

    def forward(self, graphs, lattices, state_attrs, multihot, dop_levels, aux_feats):
        import dgl
        device    = lattices.device
        batched_g = dgl.batch(graphs).to(device)

        sa_list = []
        for s in state_attrs:
            if s is not None:
                sa_list.append(
                    s.float().to(device) if isinstance(s, torch.Tensor)
                    else torch.tensor(np.array(s), dtype=torch.float32).to(device))
        state_attr = torch.stack(sa_list) if sa_list else None

        energies    = self.potential(batched_g, lattices, state_attr)[0]
        if energies.dim() == 0:
            energies = energies.unsqueeze(0)
        graph_feat  = self.energy_proj(energies.view(-1, 1))

        dop_feat    = self.dopant_mlp(torch.cat([multihot, dop_levels], dim=1))
        syn_feat    = self.synergy_mlp(self._pairwise(multihot))

        x = torch.cat([graph_feat, dop_feat, syn_feat, aux_feats], dim=1)
        h = self.trunk(x)
        return self.head_cap(h).squeeze(1), self.head_ehull(h).squeeze(1)


# ══════════════════════════════════════════════════════════════════
# 3. TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════

def _forward(model, batch, device):
    return model(
        batch["graphs"],
        batch["lattices"].to(device),
        batch["state_attrs"],
        batch["multihot"].to(device),
        batch["dop_levels"].to(device),
        batch["aux_feats"].to(device),
    )


def train_one_epoch(model, loader, optimizer, device,
                    w_cap=1.0, w_ehull=2.0,
                    huber_delta=1.0, accum_steps=4):
    """
    One training epoch with:
      - HuberLoss   : robust to the tiny ehull range (insensitive to outliers)
      - Gradient accumulation : effective batch = batch_size × accum_steps
    """
    model.train()
    cap_crit  = nn.HuberLoss(delta=huber_delta)
    ehull_crit = nn.HuberLoss(delta=huber_delta)
    total = 0.0
    optimizer.zero_grad()
    for step, batch in enumerate(loader, 1):
        cap_p, eh_p = _forward(model, batch, device)
        loss = (w_cap   * cap_crit(cap_p,  batch["cap_target"].to(device))
              + w_ehull * ehull_crit(eh_p,  batch["ehull_target"].to(device)))
        # Scale loss by accumulation steps so gradients are averaged
        (loss / accum_steps).backward()
        total += loss.item()
        if step % accum_steps == 0 or step == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
    return total / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device, scaler_cap, scaler_ehull):
    model.eval()
    cap_p_all, cap_t_all, eh_p_all, eh_t_all = [], [], [], []
    for batch in loader:
        cp, ep = _forward(model, batch, device)
        cap_p_all.extend(cp.cpu().numpy())
        cap_t_all.extend(batch["cap_target"].numpy())
        eh_p_all.extend(ep.cpu().numpy())
        eh_t_all.extend(batch["ehull_target"].numpy())

    def inv(sc, arr):
        return sc.inverse_transform(np.array(arr).reshape(-1, 1)).flatten()

    cap_pred = inv(scaler_cap,   cap_p_all)
    cap_true = inv(scaler_cap,   cap_t_all)
    eh_pred  = inv(scaler_ehull, eh_p_all)
    eh_true  = inv(scaler_ehull, eh_t_all)

    r2_cap  = r2_score(cap_true,  cap_pred)
    r2_eh   = r2_score(eh_true,   eh_pred)
    # Combined score: capacity R² weighted 70%, ehull R² weighted 30%
    combined = 0.7 * r2_cap + 0.3 * r2_eh
    return {
        "r2_capacity":  r2_cap,
        "mae_capacity": mean_absolute_error(cap_true,  cap_pred),
        "r2_ehull":     r2_eh,
        "mae_ehull":    mean_absolute_error(eh_true,   eh_pred),
        "combined_r2":  combined,
    }


# ══════════════════════════════════════════════════════════════════
# 4. M3GNET HELPER
# ══════════════════════════════════════════════════════════════════

def load_pretrained(model_name: str = "M3GNet-MP-2021.2.8-PES"):
    """Load the M3GNet potential and extract element_types."""
    pretrained = matgl.load_model(model_name)
    pretrained.calc_forces = pretrained.calc_stresses = pretrained.calc_hessian = False

    element_types = (getattr(pretrained, "element_types", None)
                     or getattr(pretrained.model, "element_types", None))

    if element_types is None:
        import json as _j, pathlib as _pl
        cache_dir = _pl.Path.home() / ".cache" / "matgl" / model_name
        model_json = cache_dir / "model.json"
        if model_json.exists():
            data = _j.loads(model_json.read_text())
            element_types = (data.get("element_types")
                             or data.get("elements")
                             or data.get("args", {}).get("element_types"))

    return pretrained, element_types


# ══════════════════════════════════════════════════════════════════
# 5. PREDICTION — sweep ALL combos for a new CIF
# ══════════════════════════════════════════════════════════════════

def predict_best_dopants(cif_path: str, models_dir: str, topk: int = 10):
    import dgl
    from pymatgen.core import Structure
    from matgl.ext.pymatgen import Structure2Graph

    out_dir = Path(models_dir)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load scalers
    scaler_cap   = joblib.load(out_dir / "scaler_cap.pkl")
    scaler_ehull = joblib.load(out_dir / "scaler_ehull.pkl")

    # Load metadata (dopant vocab, levels, etc. — saved during training)
    with open(out_dir / "metadata.json") as f:
        meta = json.load(f)

    all_dopants    = meta["all_dopants"]
    dopant_to_idx  = {d: i for i, d in enumerate(all_dopants)}
    sweep_levels   = meta["sweep_levels"]      # levels inferred from training data
    n_dopants      = len(all_dopants)

    # Load model
    pretrained, element_types = load_pretrained(meta.get("m3gnet_model", "M3GNet-MP-2021.2.8-PES"))
    model = M3GNetMultiDopantPredictor(pretrained, n_dopants=n_dopants).to(device)
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    model.eval()

    # Process CIF
    struct = Structure.from_file(cif_path)
    gc     = Structure2Graph(element_types=element_types, cutoff=5.0)
    g, sa, _ = gc.get_graph(struct)
    lat    = torch.tensor(np.array(struct.lattice.matrix),
                          dtype=torch.float32).unsqueeze(0).to(device)
    # spacegroup from CIF, fall back to 0 if unavailable
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        sg = float(SpacegroupAnalyzer(struct).get_space_group_number())
    except Exception:
        sg = 0.0
    aux = torch.tensor([[struct.volume, struct.density, float(len(struct)), sg]],
                       dtype=torch.float32).to(device)

    log.info(f"Structure: {struct.composition.reduced_formula}  "
             f"({len(struct)} sites, sg={int(sg)}, vol={struct.volume:.1f} Å³)")
    log.info(f"Dopant vocab ({n_dopants}): {all_dopants}")
    log.info(f"Sweep levels: {sweep_levels}")

    # Build ALL combos: single + dual + ternary
    combos = [("pristine", [], [])]

    # Single dopants
    for d in all_dopants:
        for lv in sweep_levels:
            combos.append(("single", [d], [lv]))

    # Dual dopants
    for d1, d2 in itertools.combinations(all_dopants, 2):
        for lv1 in sweep_levels:
            for lv2 in sweep_levels:
                combos.append(("dual", [d1, d2], [lv1, lv2]))

    # Ternary dopants
    for d1, d2, d3 in itertools.combinations(all_dopants, 3):
        for lv in sweep_levels:
            combos.append(("ternary", [d1, d2, d3], [lv, lv, lv]))

    log.info(f"Evaluating {len(combos):,} dopant combinations …")

    results = []
    with torch.no_grad():
        for combo_type, dopants, levels in combos:
            mh, lv = encode_dopants(dopants, levels, all_dopants, dopant_to_idx)
            mh_t   = torch.tensor(mh, dtype=torch.float32).unsqueeze(0).to(device)
            lv_t   = torch.tensor(lv, dtype=torch.float32).unsqueeze(0).to(device)

            cap_s, eh_s = model([g], lat, [sa], mh_t, lv_t, aux)
            cap   = float(scaler_cap.inverse_transform(
                          cap_s.cpu().numpy().reshape(-1, 1)))
            ehull = float(scaler_ehull.inverse_transform(
                          eh_s.cpu().numpy().reshape(-1, 1)))

            label = "Pristine" if not dopants else "+".join(
                f"{d}_{lv:.2f}" for d, lv in zip(dopants, levels))

            results.append({
                "combo_type":           combo_type,
                "dopant_combo":         label,
                "n_dopants":            len(dopants),
                "dopants":              ", ".join(dopants) if dopants else "—",
                "levels":               ", ".join(f"{l:.3f}" for l in levels) if levels else "—",
                "capacity_mAhg":        round(cap,   1),
                "energy_above_hull_eV": round(ehull, 5),
                "score":                round(cap - 40 * ehull, 2),
            })

    out_df = (pd.DataFrame(results)
                .sort_values("score", ascending=False)
                .reset_index(drop=True))
    out_df.index += 1

    # ── Summary per combo type ──────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  TOP {topk} DOPANT STRATEGIES  —  {Path(cif_path).name}")
    print(f"{'='*80}")
    print(f"{'Rank':<5} {'Type':<10} {'Combo':<40} {'Cap(mAh/g)':<12} {'E_hull(eV)':<12} Score")
    print("-" * 80)
    for i, row in out_df.head(topk).iterrows():
        print(f"{i:<5} {row['combo_type']:<10} {row['dopant_combo']:<40} "
              f"{row['capacity_mAhg']:<12} {row['energy_above_hull_eV']:<12} {row['score']}")

    # ── Per-type top-1 ──────────────────────────────────────────
    print(f"\n{'─'*80}")
    print("  BEST PER CATEGORY")
    print(f"{'─'*80}")
    for ctype in ["pristine", "single", "dual", "ternary"]:
        sub = out_df[out_df["combo_type"] == ctype]
        if sub.empty:
            continue
        best = sub.iloc[0]
        print(f"  {ctype.upper():<10}  {best['dopant_combo']:<40}  "
              f"Cap={best['capacity_mAhg']} mAh/g  E_hull={best['energy_above_hull_eV']} eV  "
              f"Score={best['score']}")
    print(f"{'='*80}\n")

    out_csv = Path(cif_path).stem + "_predictions.csv"
    out_df.to_csv(out_csv, index_label="rank")
    log.info(f"Full results → {out_csv}")
    return out_df


# ══════════════════════════════════════════════════════════════════
# 6. MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="M3GNet Multi-Dopant Predictor — train or predict")
    # ── Shared ──────────────────────────────────────────────────
    parser.add_argument("--predict",        action="store_true",
                        help="Run inference instead of training")
    parser.add_argument("--cif",            type=str,
                        help="CIF file to predict on (inference mode)")
    parser.add_argument("--models_dir",     type=str, default="models_v2/",
                        help="Directory with saved model weights and metadata")
    parser.add_argument("--topk",           type=int, default=10,
                        help="Number of top dopant combos to display")
    # ── Training ────────────────────────────────────────────────
    parser.add_argument("--csv",            type=str, default="17mar/full_dataset_v2.csv",
                        help="Training data CSV")
    parser.add_argument("--cif_dir",        type=str, default="17mar/cif_files/",
                        help="Directory containing CIF files referenced by the CSV")
    parser.add_argument("--epochs",         type=int,   default=100)
    parser.add_argument("--batch_size",     type=int,   default=32,
                        help="Per-GPU mini-batch size")
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--w_cap",          type=float, default=1.0,
                        help="Loss weight for capacity head")
    parser.add_argument("--w_ehull",        type=float, default=1.0,
                        help="Loss weight for energy-above-hull head")
    parser.add_argument("--huber_delta",    type=float, default=1.0,
                        help="Huber loss delta (transition from quadratic to linear)")
    parser.add_argument("--accum_steps",    type=int,   default=2,
                        help="Gradient accumulation steps (effective_batch = batch×accum)")
    parser.add_argument("--patience",       type=int,   default=20,
                        help="Early stopping patience (epochs without combined_r2 improvement)")
    parser.add_argument("--lr_patience",    type=int,   default=8,
                        help="ReduceLROnPlateau patience before LR is halved")
    parser.add_argument("--freeze_encoder", action="store_true",
                        help="Freeze M3GNet backbone (fine-tune heads only)")
    parser.add_argument("--out",            type=str, default="models_v2/",
                        help="Output directory for model artifacts")
    parser.add_argument("--max_rows",       type=int, default=None,
                        help="Limit training rows (debugging)")
    parser.add_argument("--val_frac",       type=float, default=0.15,
                        help="Fraction of data for validation")
    parser.add_argument("--test_frac",      type=float, default=0.15,
                        help="Fraction of data for test")
    parser.add_argument("--m3gnet_model",   type=str,
                        default="M3GNet-MP-2021.2.8-PES",
                        help="Name of the matgl M3GNet model to use as backbone")
    parser.add_argument("--num_workers",    type=int, default=4,
                        help="DataLoader workers for training")
    args = parser.parse_args()

    # ── INFERENCE MODE ─────────────────────────────────────────
    if args.predict:
        if not args.cif:
            parser.error("--cif is required in predict mode")
        predict_best_dopants(args.cif, args.models_dir, args.topk)
        return

    # ── TRAINING MODE ──────────────────────────────────────────
    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Load dataset
    log.info(f"Loading dataset: {args.csv}")
    df = pd.read_csv(args.csv)

    # Fill missing dopant/level columns gracefully
    for col in [c for c in df.columns if c.startswith("dopant")]:
        df[col] = df[col].fillna("none")
    for col in [c for c in df.columns if c.startswith("level")]:
        df[col] = df[col].fillna(0.0)

    if args.max_rows:
        df = df.head(args.max_rows)
        log.info(f"Quick-test mode: using first {args.max_rows} rows")

    # Derive dopant vocab + sweep levels from the actual data
    all_dopants, dopant_to_idx = build_dopant_vocab(df)
    sweep_levels               = build_level_vocab(df)
    n_dopants                  = len(all_dopants)
    log.info(f"Dopant vocab ({n_dopants}): {all_dopants}")
    log.info(f"Unique doping levels from data: {sweep_levels}")

    # Summarise doping types (only numbered dopant columns)
    d_cols = [c for c in df.columns if re.fullmatch(r"dopant\d+", c)]
    n_active = df[d_cols].apply(lambda r: (r.astype(str) != "none").sum(), axis=1)
    type_counts = n_active.value_counts().sort_index().to_dict()
    type_labels = {0: "pristine", 1: "single", 2: "dual", 3: "ternary"}
    log.info("Doping type counts: "
             + ", ".join(f"{type_labels.get(k, str(k)+'-dopant')}: {v}"
                         for k, v in type_counts.items()))

    # Train / val / test split (no stratify needed — single structure_type)
    train_df, test_df = train_test_split(df, test_size=args.test_frac,
                                          random_state=SEED)
    train_df, val_df  = train_test_split(train_df, test_size=args.val_frac,
                                          random_state=SEED)
    log.info(f"Split: train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    # Datasets
    ds_kwargs = dict(all_dopants=all_dopants,
                     dopant_to_idx=dopant_to_idx,
                     cif_dir=args.cif_dir)
    train_ds = MultiDopantDataset(train_df, fit_scalers=True, **ds_kwargs)
    val_ds   = MultiDopantDataset(val_df,
                                   scaler_cap=train_ds.scaler_cap,
                                   scaler_ehull=train_ds.scaler_ehull, **ds_kwargs)
    test_ds  = MultiDopantDataset(test_df,
                                   scaler_cap=train_ds.scaler_cap,
                                   scaler_ehull=train_ds.scaler_ehull, **ds_kwargs)

    # M3GNet backbone
    log.info(f"Loading {args.m3gnet_model} …")
    pretrained, element_types = load_pretrained(args.m3gnet_model)

    from matgl.ext.pymatgen import Structure2Graph
    gc       = Structure2Graph(element_types=element_types, cutoff=5.0)
    _collate = partial(collate_fn, graph_converter=gc, cache_dir="graphs_cache")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=_collate, num_workers=args.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              collate_fn=_collate, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              collate_fn=_collate, num_workers=0)

    # Build model — n_dopants is dynamic!
    if args.freeze_encoder:
        for p in pretrained.parameters():
            p.requires_grad_(False)
        log.info("M3GNet backbone frozen")

    model = M3GNetMultiDopantPredictor(pretrained, n_dopants=n_dopants).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Trainable parameters: {n_trainable:,}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4)

    # ReduceLROnPlateau: halve LR when combined_r2 stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5,
        patience=args.lr_patience, min_lr=1e-6, verbose=False)

    best_combined = -np.inf
    no_improve    = 0
    history       = []

    log.info(f"Training: epochs={args.epochs}  batch={args.batch_size}  "
             f"accum={args.accum_steps}  eff_batch={args.batch_size*args.accum_steps}  "
             f"lr={args.lr}  w_cap={args.w_cap}  w_ehull={args.w_ehull}  "
             f"patience={args.patience}")

    for epoch in range(1, args.epochs + 1):
        tloss = train_one_epoch(
            model, train_loader, optimizer, device,
            args.w_cap, args.w_ehull,
            args.huber_delta, args.accum_steps)
        vm = evaluate(model, val_loader, device,
                      train_ds.scaler_cap, train_ds.scaler_ehull)
        scheduler.step(vm["combined_r2"])
        history.append({"epoch": epoch, "train_loss": tloss, **vm})

        cur_lr = optimizer.param_groups[0]["lr"]
        log.info(f"Ep {epoch:3d} | loss={tloss:.4f} | "
                 f"R²_cap={vm['r2_capacity']:.3f}  MAE_cap={vm['mae_capacity']:.2f} | "
                 f"R²_hull={vm['r2_ehull']:.3f}  MAE_hull={vm['mae_ehull']:.4f} | "
                 f"combined={vm['combined_r2']:.3f} | lr={cur_lr:.2e}")

        # Best model on combined R²
        if vm["combined_r2"] > best_combined:
            best_combined = vm["combined_r2"]
            no_improve    = 0
            torch.save(model.state_dict(), Path(args.out) / "best_model.pt")
            log.info(f"  ✓ New best combined_r2={best_combined:.4f}  "
                     f"(R²_cap={vm['r2_capacity']:.3f}  R²_hull={vm['r2_ehull']:.3f})  saved")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                log.info(f"  Early stopping at epoch {epoch} "
                         f"(no improvement for {args.patience} epochs)")
                break

    # Final test evaluation
    model.load_state_dict(torch.load(Path(args.out) / "best_model.pt",
                                     map_location=device))
    tm = evaluate(model, test_loader, device,
                  train_ds.scaler_cap, train_ds.scaler_ehull)
    log.info("── Test Results ──────────────────────────────────────")
    for k, v in tm.items():
        log.info(f"  {k}: {v:.4f}")
    log.info(f"  Best val combined_r2 achieved: {best_combined:.4f}")

    # Save artifacts
    pd.DataFrame(history).to_csv(Path(args.out) / "training_history.csv", index=False)
    joblib.dump(train_ds.scaler_cap,   Path(args.out) / "scaler_cap.pkl")
    joblib.dump(train_ds.scaler_ehull, Path(args.out) / "scaler_ehull.pkl")

    meta = {
        "all_dopants":    all_dopants,
        "dopant_to_idx":  dopant_to_idx,
        "sweep_levels":   sweep_levels,
        "n_dopants":      n_dopants,
        "m3gnet_model":   args.m3gnet_model,
        "type_counts":    {str(k): v for k, v in type_counts.items()},
        "test_metrics":   tm,
        "split": {
            "train": len(train_df),
            "val":   len(val_df),
            "test":  len(test_df),
        },
        "args": vars(args),
    }
    with open(Path(args.out) / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    log.info(f"All artifacts saved → {args.out}")


if __name__ == "__main__":
    main()
