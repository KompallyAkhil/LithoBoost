# ./run.sh --cif cif_files/filename.cif --models_dir models/ --topk 5
"""
Step 2: M3GNet Model Training
==============================
Defines a multi-task M3GNet-based model that jointly predicts:
  - capacity_mAhg       (regression, primary target)
  - energy_above_hull_eV (regression, stability target)

Architecture:
  M3GNet encoder (frozen or fine-tuned) → graph embedding
  + dopant embedding (learnable, 9 classes)
  + doping_level scalar
  → shared MLP trunk
  → two output heads (capacity, e_hull)

Run:
    python 2_train_m3gnet.py \
        --csv data/processed_dataset.csv \
        --cif_dir cif_files/ \
        --epochs 100 \
        --batch_size 32 \
        --lr 1e-3 \
        --out models/
"""

import os
import argparse
import json
import logging
import random
from pathlib import Path

# ── CRITICAL: set matgl backend to DGL BEFORE any matgl/dgl imports ───────────
# matgl 2.x defaults to PyG backend; the pretrained M3GNet checkpoint is DGL.
# This must happen before any `import matgl` or `import dgl` elsewhere.
os.environ["MATGL_DEFAULT_BACKEND"] = "DGL"
import matgl
# matgl 1.x uses DGL by default; set_backend() only exists in matgl 2.x

# ──────────────────────────────────────────────────────────────────────────────

# Suppress the repeated CUDA driver version warning (we know, we are on CPU)
import warnings
warnings.filterwarnings("ignore", message="CUDA initialization.*")
import logging as _logging
_logging.getLogger("torch").setLevel(_logging.ERROR)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ── Constants ──────────────────────────────────────────────────────────────────
DOPANT_LIST = ["none", "Al", "Co", "Fe", "Mg", "Mn", "Ni", "Ti", "Zr"]
DOPANT_TO_IDX = {d: i for i, d in enumerate(DOPANT_LIST)}
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  PyTorch Dataset
# ══════════════════════════════════════════════════════════════════════════════

class DopantDataset(Dataset):
    """
    Loads pymatgen Structures lazily from CIF paths.
    Returns (structure, dopant_idx, doping_level, capacity, e_hull).

    When using with matgl's M3GNet, structures are converted to DGL graphs
    inside the collate_fn so the graph builder can work in batch.
    """

    def __init__(self, df: pd.DataFrame, scaler_cap=None, scaler_ehull=None, fit_scalers=False):
        self.df = df.reset_index(drop=True)

        # Fit or apply scalers for regression targets
        cap = df["capacity_mAhg"].values.reshape(-1, 1)
        ehull = df["energy_above_hull_eV"].values.reshape(-1, 1)

        if fit_scalers:
            self.scaler_cap = StandardScaler().fit(cap)
            self.scaler_ehull = StandardScaler().fit(ehull)
        else:
            self.scaler_cap = scaler_cap
            self.scaler_ehull = scaler_ehull

        self.cap_scaled = self.scaler_cap.transform(cap).flatten()
        self.ehull_scaled = self.scaler_ehull.transform(ehull).flatten()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            "cif_path": row["cif_path"],
            "dopant_idx": int(row["dopant_idx"]),
            "doping_level": float(row["doping_level"]),
            # Auxiliary structural scalars (volume, density, etc.)
            "volume": float(row["volume_A3"]),
            "density": float(row["density_g_cm3"]),
            "n_sites": float(row["n_sites"]),
            "spacegroup": float(row["spacegroup_number"]),
            "capacity_scaled": float(self.cap_scaled[idx]),
            "ehull_scaled": float(self.ehull_scaled[idx]),
        }


def collate_fn(batch, graph_converter):
    """
    Custom collate: reads CIF, builds DGL graph per sample.
    Stores lattice matrices alongside graphs for Potential.forward.
    """
    from pymatgen.core import Structure
    import warnings
    import numpy as np

    graphs, state_attrs, lattices = [], [], []
    dopant_idxs, doping_levels = [], []
    aux_feats, cap_targets, ehull_targets = [], [], []

    for item in batch:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            struct = Structure.from_file(item["cif_path"])

        result = graph_converter.get_graph(struct)
        g, state_attr = result[0], result[1]

        # Extract lattice matrix from structure (3x3 tensor)
        lat = torch.tensor(np.array(struct.lattice.matrix), dtype=torch.float32)

        graphs.append(g)
        state_attrs.append(state_attr)
        lattices.append(lat)
        dopant_idxs.append(item["dopant_idx"])
        doping_levels.append(item["doping_level"])
        aux_feats.append([item["volume"], item["density"],
                          item["n_sites"], item["spacegroup"]])
        cap_targets.append(item["capacity_scaled"])
        ehull_targets.append(item["ehull_scaled"])

    return {
        "graphs":      graphs,                                            # list[DGLGraph]
        "state_attrs": state_attrs,                                       # list
        "lattices":    torch.stack(lattices),                             # (B, 3, 3)
        "dopant_idx":  torch.tensor(dopant_idxs,   dtype=torch.long),
        "doping_level":torch.tensor(doping_levels, dtype=torch.float32),
        "aux_feats":   torch.tensor(aux_feats,     dtype=torch.float32),
        "cap_target":  torch.tensor(cap_targets,   dtype=torch.float32),
        "ehull_target":torch.tensor(ehull_targets, dtype=torch.float32),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Model
# ══════════════════════════════════════════════════════════════════════════════

class M3GNetDopantPredictor(nn.Module):
    """
    Multi-task regressor built on top of a pre-trained M3GNet encoder.

    Inputs per sample:
      - DGL crystal graph (atom types, bond distances, angles) → M3GNet → 64-d embedding
      - dopant_idx      → learnable embedding (64-d)
      - doping_level    → scalar
      - aux_feats       → 4 structural scalars

    Trunk: [64 + 64 + 1 + 4] = 133 → MLP → 128 → 64
    Heads: two linear layers (capacity, e_hull)

    Loss: weighted MSE  L = w_cap * MSE(cap) + w_ehull * MSE(ehull)
    """

    def __init__(
        self,
        m3gnet_potential,        # matgl Potential wrapper (from matgl.load_model)
        n_dopants: int = 9,
        dopant_emb_dim: int = 64,
        graph_emb_dim: int = 64,
        aux_dim: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        # Store the full Potential wrapper (not just .model) so forward()
        # can call potential.forward(g, lat, state_attr) which sets pos/pbc_offshift
        self.potential     = m3gnet_potential
        self.graph_emb_dim = graph_emb_dim

        # Project scalar energy output (1-d) → graph_emb_dim
        self.energy_proj = nn.Linear(1, graph_emb_dim)

        self.dopant_emb = nn.Embedding(n_dopants, dopant_emb_dim)

        trunk_in = graph_emb_dim + dopant_emb_dim + 1 + aux_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
        )
        self.head_cap   = nn.Linear(64, 1)
        self.head_ehull = nn.Linear(64, 1)

    def forward(self, graphs, lattices, state_attrs, dopant_idx, doping_level, aux_feats):
        """
        graphs       : list[DGLGraph] from Structure2Graph.get_graph()
        lattices     : (B, 3, 3) lattice matrices — needed by Potential.forward
        state_attrs  : list of state attribute arrays
        dopant_idx   : (B,) long
        doping_level : (B,) float
        aux_feats    : (B, 4) float

        Calls Potential.forward(g, lat, state_attr) which:
          1. Sets g.ndata["pos"] from frac_coords + lattice
          2. Sets g.edata["pbc_offshift"] from pbc_offset + lattice
          3. Runs M3GNet message passing
          4. Returns (total_energies, forces, stresses, hessian)

        We use total_energies (per-atom energies, shape (B,)) projected
        through a learned linear layer as our graph embedding.
        """
        import dgl
        import numpy as np

        device = lattices.device
        batched_g = dgl.batch(graphs).to(device)

        # state_attr: (B, state_dim) float tensor or None
        if state_attrs[0] is not None:
            sa_list = []
            for s in state_attrs:
                if isinstance(s, torch.Tensor):
                    sa_list.append(s.float().to(device))
                else:
                    sa_list.append(torch.tensor(np.array(s), dtype=torch.float32).to(device))
            state_attr = torch.stack(sa_list)
        else:
            state_attr = None

        # Call Potential.forward — this sets pos and pbc_offshift correctly
        # Returns (total_energies, forces, stresses, hessian)
        # total_energies shape: (B,) — summed per-atom energies per structure
        outputs        = self.potential(batched_g, lattices, state_attr)
        total_energies = outputs[0]
        # Ensure shape is (B,) regardless of scalar vs vector output
        if total_energies.dim() == 0:
            total_energies = total_energies.unsqueeze(0)
        total_energies = total_energies.view(-1)                      # (B,)
        graph_feat     = self.energy_proj(total_energies.unsqueeze(1))# (B, graph_emb_dim)

        d_emb = self.dopant_emb(dopant_idx)   # (B, dopant_emb_dim)
        dl    = doping_level.unsqueeze(1)     # (B, 1)

        x = torch.cat([graph_feat, d_emb, dl, aux_feats], dim=1)
        h = self.trunk(x)
        return self.head_cap(h).squeeze(1), self.head_ehull(h).squeeze(1)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Training utilities
# ══════════════════════════════════════════════════════════════════════════════

def weighted_mse(pred, target, weight=1.0):
    return weight * nn.functional.mse_loss(pred, target)


def train_one_epoch(model, loader, optimizer, device, w_cap=1.0, w_ehull=0.5):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        graphs      = batch["graphs"]
        dopant_idx  = batch["dopant_idx"].to(device)
        doping_lvl  = batch["doping_level"].to(device)
        aux         = batch["aux_feats"].to(device)
        cap_t       = batch["cap_target"].to(device)
        ehull_t     = batch["ehull_target"].to(device)

        lattices    = batch["lattices"].to(device)
        state_attrs = batch["state_attrs"]
        cap_p, ehull_p = model(graphs, lattices, state_attrs, dopant_idx, doping_lvl, aux)
        loss = weighted_mse(cap_p, cap_t, w_cap) + weighted_mse(ehull_p, ehull_t, w_ehull)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, scaler_cap, scaler_ehull):
    model.eval()
    all_cap_p, all_cap_t = [], []
    all_ehull_p, all_ehull_t = [], []

    for batch in loader:
        graphs     = batch["graphs"]
        dopant_idx = batch["dopant_idx"].to(device)
        doping_lvl = batch["doping_level"].to(device)
        aux        = batch["aux_feats"].to(device)

        lattices    = batch["lattices"].to(device)
        state_attrs = batch["state_attrs"]
        cap_p, ehull_p = model(graphs, lattices, state_attrs, dopant_idx, doping_lvl, aux)
        all_cap_p.extend(cap_p.cpu().numpy())
        all_cap_t.extend(batch["cap_target"].numpy())
        all_ehull_p.extend(ehull_p.cpu().numpy())
        all_ehull_t.extend(batch["ehull_target"].numpy())

    # Inverse-transform back to original scale
    cap_pred  = scaler_cap.inverse_transform(np.array(all_cap_p).reshape(-1, 1)).flatten()
    cap_true  = scaler_cap.inverse_transform(np.array(all_cap_t).reshape(-1, 1)).flatten()
    eh_pred   = scaler_ehull.inverse_transform(np.array(all_ehull_p).reshape(-1, 1)).flatten()
    eh_true   = scaler_ehull.inverse_transform(np.array(all_ehull_t).reshape(-1, 1)).flatten()

    return {
        "r2_capacity":  r2_score(cap_true, cap_pred),
        "mae_capacity": mean_absolute_error(cap_true, cap_pred),
        "r2_ehull":     r2_score(eh_true, eh_pred),
        "mae_ehull":    mean_absolute_error(eh_true, eh_pred),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Main training script
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        default="data/processed_dataset.csv")
    parser.add_argument("--cif_dir",    default="cif_files/")
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--w_cap",      type=float, default=1.0,
                        help="Loss weight for capacity head")
    parser.add_argument("--w_ehull",    type=float, default=0.5,
                        help="Loss weight for e_hull head")
    parser.add_argument("--freeze_encoder", action="store_true",
                        help="Freeze M3GNet backbone (faster, less data needed)")
    parser.add_argument("--out",        default="models/")
    parser.add_argument("--max_rows",   type=int, default=None,
                        help="Limit rows for quick smoke-test (e.g. --max_rows 200)")
    args = parser.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Load data ──────────────────────────────────────────────────────────────
    df = pd.read_csv(args.csv)
    # Normalize Windows-style backslash paths → forward slashes (Linux compatibility)
    df["cif_path"] = df["cif_path"].str.replace("\\", "/", regex=False)
    if args.max_rows:
        df = df.head(args.max_rows)
        log.info(f"Quick-test mode: using first {args.max_rows} rows")
    train_df, test_df = train_test_split(df, test_size=0.15, random_state=SEED,
                                         stratify=df["structure_type"])
    train_df, val_df  = train_test_split(train_df, test_size=0.15, random_state=SEED,
                                         stratify=train_df["structure_type"])
    log.info(f"Split: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    train_ds = DopantDataset(train_df, fit_scalers=True)
    val_ds   = DopantDataset(val_df,   scaler_cap=train_ds.scaler_cap,
                             scaler_ehull=train_ds.scaler_ehull)
    test_ds  = DopantDataset(test_df,  scaler_cap=train_ds.scaler_cap,
                             scaler_ehull=train_ds.scaler_ehull)

    # ── M3GNet encoder + graph converter ──────────────────────────────────────
    from matgl.ext.pymatgen import Structure2Graph
    from functools import partial
    import platform

    # Load pretrained model first (matgl + DGL backend already set at module top)
    log.info("Loading pretrained M3GNet-MP-2021.2.8-PES...")
    pretrained = matgl.load_model("M3GNet-MP-2021.2.8-PES")
    # We only need energies as graph embeddings, not forces/stresses.
    # Disabling these prevents Potential.forward from calling torch.autograd.grad()
    # which fails inside torch.no_grad() blocks (evaluation loop).
    pretrained.calc_forces  = False
    pretrained.calc_stresses = False
    pretrained.calc_hessian  = False

    # element_types location varies by matgl version:
    #   matgl <1.x  → pretrained.element_types
    #   matgl 2.x   → pretrained.model.element_types  (or in model.json)
    element_types = (
        getattr(pretrained, "element_types", None)
        or getattr(pretrained.model, "element_types", None)
    )
    if element_types is None:
        # Final fallback: parse directly from the cached model.json
        import json as _json, pathlib as _pl
        _cache = _pl.Path.home() / ".cache" / "matgl" / "M3GNet-MP-2021.2.8-PES"
        _data  = _json.loads((_cache / "model.json").read_text())
        element_types = (
            _data.get("element_types")
            or _data.get("elements")
            or _data.get("args", {}).get("element_types")
        )
    if element_types is None:
        raise RuntimeError(
            "Could not find element_types in pretrained model. "
            "Run: python -c 'import matgl; matgl.clear_cache()' then retry."
        )
    log.info(f"Element types: {len(element_types)} elements")

    graph_converter = Structure2Graph(element_types=element_types, cutoff=5.0)
    _collate = partial(collate_fn, graph_converter=graph_converter)

    # num_workers=0 required on Windows
    num_workers = 0 if platform.system() == "Windows" else 4
    log.info(f"DataLoader num_workers: {num_workers}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=_collate, num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              collate_fn=_collate, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              collate_fn=_collate, num_workers=0)
    if args.freeze_encoder:
        for p in pretrained.parameters():
            p.requires_grad_(False)
        log.info("Potential frozen — only head/trunk weights will be trained")

    # Pass full Potential wrapper so forward() calls potential(g, lat, state_attr)
    # which correctly sets g.ndata[pos] and g.edata[pbc_offshift]
    model = M3GNetDopantPredictor(pretrained).to(device)
    log.info(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Training loop ──────────────────────────────────────────────────────────
    best_val_r2 = -np.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device,
                                     args.w_cap, args.w_ehull)
        val_metrics = evaluate(model, val_loader, device,
                               train_ds.scaler_cap, train_ds.scaler_ehull)
        scheduler.step()

        val_r2 = val_metrics["r2_capacity"]
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)

        if epoch % 10 == 0 or epoch == 1:
            log.info(
                f"Ep {epoch:3d} | loss={train_loss:.4f} | "
                f"R²_cap={val_r2:.3f}  MAE_cap={val_metrics['mae_capacity']:.2f} mAh/g | "
                f"R²_hull={val_metrics['r2_ehull']:.3f}  MAE_hull={val_metrics['mae_ehull']:.4f} eV"
            )

        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            torch.save(model.state_dict(), f"{args.out}/best_model.pt")

    # ── Test evaluation ────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(f"{args.out}/best_model.pt", map_location=device))
    test_metrics = evaluate(model, test_loader, device,
                            train_ds.scaler_cap, train_ds.scaler_ehull)
    log.info("\n── Test Set Results ─────────────────────────────────")
    for k, v in test_metrics.items():
        log.info(f"  {k}: {v:.4f}")
    log.info("─────────────────────────────────────────────────────")

    # ── Save artifacts ─────────────────────────────────────────────────────────
    pd.DataFrame(history).to_csv(f"{args.out}/training_history.csv", index=False)

    import joblib
    joblib.dump(train_ds.scaler_cap,   f"{args.out}/scaler_cap.pkl")
    joblib.dump(train_ds.scaler_ehull, f"{args.out}/scaler_ehull.pkl")

    metadata = {
        "dopant_list": DOPANT_LIST,
        "dopant_to_idx": DOPANT_TO_IDX,
        "test_metrics": test_metrics,
        "args": vars(args),
    }
    with open(f"{args.out}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    log.info(f"Artifacts saved to {args.out}/")


if __name__ == "__main__":
    main()