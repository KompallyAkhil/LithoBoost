"""
Step 3: Inference — Top-K Dopant Prediction
=============================================
Given a host crystal structure CIF file, predicts the top-K dopant
elements and optimal concentrations that maximise capacity while
maintaining thermodynamic stability.

Run:
    python 3_predict_topk.py --cif cif_files/mp-1236127_LiO8.cif --models_dir models/ --topk 5
    python 3_predict_topk.py --cif cif_files/mp-1236127_LiO8.cif --strategy capacity
    python 3_predict_topk.py --cif cif_files/mp-1236127_LiO8.cif --strategy weighted
"""

import os
import warnings
warnings.filterwarnings("ignore", message="CUDA initialization.*")
warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF.*")

# ── Set DGL backend BEFORE any matgl/dgl imports ──────────────────────────────
os.environ["MATGL_DEFAULT_BACKEND"] = "DGL"
import matgl
# matgl.set_backend("DGL")
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import json
import logging
import sys
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", force=True)

setup_logging()

CANDIDATE_DOPANTS   = ["Al", "Co", "Fe", "Mg", "Mn", "Ni", "Ti", "Zr"]
CANDIDATE_CONCS     = [0.02, 0.05, 0.10]
DOPANT_LIST         = ["none", "Al", "Co", "Fe", "Mg", "Mn", "Ni", "Ti", "Zr"]
DOPANT_TO_IDX       = {d: i for i, d in enumerate(DOPANT_LIST)}
STABILITY_THRESHOLD = 0.1


# ── Model definition (mirrors train_model.py) ─────────────────────────────────
class M3GNetDopantPredictor(nn.Module):
    def __init__(self, m3gnet_potential, n_dopants=9, dopant_emb_dim=64,
                 graph_emb_dim=64, aux_dim=4, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.potential     = m3gnet_potential
        self.graph_emb_dim = graph_emb_dim
        self.energy_proj   = nn.Linear(1, graph_emb_dim)
        self.dopant_emb    = nn.Embedding(n_dopants, dopant_emb_dim)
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
        import dgl
        device = lattices.device
        batched_g = dgl.batch(graphs).to(device)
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
        outputs        = self.potential(batched_g, lattices, state_attr)
        total_energies = outputs[0]
        # Ensure shape is (B,) regardless of whether potential returns scalar or vector
        if total_energies.dim() == 0:
            total_energies = total_energies.unsqueeze(0)   # scalar → (1,)
        total_energies = total_energies.view(-1)           # always (B,)
        graph_feat  = self.energy_proj(total_energies.unsqueeze(1))  # (B,1) → (B, emb)
        d_emb = self.dopant_emb(dopant_idx)
        dl    = doping_level.unsqueeze(1)
        x = torch.cat([graph_feat, d_emb, dl, aux_feats], dim=1)
        h = self.trunk(x)
        return self.head_cap(h).squeeze(1), self.head_ehull(h).squeeze(1)


# ── Load model ────────────────────────────────────────────────────────────────
def load_model_and_scalers(models_dir: str, device):
    import joblib

    with open(f"{models_dir}/metadata.json") as f:
        meta = json.load(f)

    pretrained = matgl.load_model("M3GNet-MP-2021.2.8-PES")
    pretrained.calc_forces   = False
    pretrained.calc_stresses = False
    pretrained.calc_hessian  = False

    model = M3GNetDopantPredictor(pretrained).to(device)
    # strict=False: the frozen Potential weights are already loaded from matgl.
    # We only restore the trainable parts: energy_proj, dopant_emb, trunk, heads.
    state = torch.load(f"{models_dir}/best_model.pt", map_location=device,
                       weights_only=False)
    # Remap keys: checkpoint saved as potential.model.X → current model potential.X
    remapped = {}
    for k, v in state.items():
        new_k = k.replace("potential.model.", "potential.")
        remapped[new_k] = v
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    trainable = [k for k in missing if any(
        x in k for x in ["energy_proj", "dopant_emb", "trunk", "head_"]
    )]
    if trainable:
        log.warning(f"Trainable keys not restored: {trainable}")
    else:
        log.info("Model weights loaded successfully")
    model.eval()

    scaler_cap   = joblib.load(f"{models_dir}/scaler_cap.pkl")
    scaler_ehull = joblib.load(f"{models_dir}/scaler_ehull.pkl")
    return model, scaler_cap, scaler_ehull, meta, pretrained


# ── Single prediction ─────────────────────────────────────────────────────────
@torch.no_grad()
def predict_single(model, graph_converter, structure, dopant_idx,
                   doping_level, aux_feats, scaler_cap, scaler_ehull, device):
    result     = graph_converter.get_graph(structure)
    g          = result[0]
    state_attr = result[1]
    lat        = torch.tensor(
        np.array(structure.lattice.matrix), dtype=torch.float32
    ).unsqueeze(0).to(device)   # (1, 3, 3)

    d_idx = torch.tensor([dopant_idx],   dtype=torch.long).to(device)
    d_lvl = torch.tensor([doping_level], dtype=torch.float32).to(device)
    aux   = torch.tensor([aux_feats],    dtype=torch.float32).to(device)

    cap_s, ehull_s = model([g], lat, [state_attr], d_idx, d_lvl, aux)

    cap   = scaler_cap.inverse_transform([[cap_s.item()]])[0][0]
    ehull = scaler_ehull.inverse_transform([[ehull_s.item()]])[0][0]
    return float(cap), float(ehull)


def get_aux_feats(structure) -> list:
    return [structure.volume, structure.density,
            float(len(structure)), float(structure.get_space_group_info()[1])]


# ── Pareto + ranking ──────────────────────────────────────────────────────────
def is_pareto_optimal(records):
    dominated = [False] * len(records)
    for i, ri in enumerate(records):
        for j, rj in enumerate(records):
            if i == j: continue
            if (rj["capacity"] >= ri["capacity"] and rj["e_hull"] <= ri["e_hull"] and
                    (rj["capacity"] > ri["capacity"] or rj["e_hull"] < ri["e_hull"])):
                dominated[i] = True; break
    return [not d for d in dominated]


def rank_candidates(records, strategy, topk):
    caps  = np.array([r["capacity"] for r in records])
    hulls = np.array([r["e_hull"]   for r in records])
    pareto_flags = is_pareto_optimal(records)

    if strategy == "capacity":
        scores = caps
    elif strategy == "stability":
        scores = -hulls
    elif strategy == "weighted":
        nc = (caps  - caps.min())  / (caps.max()  - caps.min()  + 1e-9)
        nh = (hulls - hulls.min()) / (hulls.max() - hulls.min() + 1e-9)
        scores = 0.7 * nc + 0.3 * (1 - nh)
    else:  # pareto
        scores = np.where(pareto_flags, caps + 1e6, caps)

    result = []
    for i in np.argsort(-scores)[:topk]:
        r = records[i].copy()
        r["pareto_optimal"] = pareto_flags[i]
        result.append(r)
    return result


# ── Main prediction function ──────────────────────────────────────────────────
def predict_topk(cif_path, models_dir, topk=5, strategy="pareto",
                 stability_filter=True):
    from pymatgen.core import Structure
    from matgl.ext.pymatgen import Structure2Graph

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    model, scaler_cap, scaler_ehull, meta, pretrained = load_model_and_scalers(
        models_dir, device
    )
    element_types = getattr(pretrained.model, "element_types", None)
    graph_converter = Structure2Graph(element_types=element_types, cutoff=5.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = Structure.from_file(cif_path)

    aux_feats = get_aux_feats(structure)
    log.info(f"Host: {structure.formula} | Sites: {len(structure)} | "
             f"Spacegroup: {structure.get_space_group_info()}")
    log.info(f"Evaluating {len(CANDIDATE_DOPANTS) * len(CANDIDATE_CONCS)} "
             f"(dopant, concentration) combinations...")

    # ── Host (none) calculation ────────────────────────────────────────────────
    host_cap, host_ehull = predict_single(
        model, graph_converter, structure,
        DOPANT_TO_IDX["none"], 0.0, aux_feats,
        scaler_cap, scaler_ehull, device
    )
    host_info = { 
        "capacity": round(host_cap, 2),
        "e_hull":   round(host_ehull, 4)
    }

    # ── Comparison calculation ─────────────────────────────────────────────────
    records = []
    for dopant, conc in product(CANDIDATE_DOPANTS, CANDIDATE_CONCS):
        cap, ehull = predict_single(
            model, graph_converter, structure,
            DOPANT_TO_IDX[dopant], conc, aux_feats,
            scaler_cap, scaler_ehull, device
        )
        records.append({
            "dopant":            dopant,
            "concentration":     conc,
            "concentration_pct": f"{int(conc*100)}%",
            "capacity":          round(cap,   2),
            "e_hull":            round(ehull, 4),
            "stable":            ehull < STABILITY_THRESHOLD,
        })

    if stability_filter:
        stable = [r for r in records if r["stable"]]
        if len(stable) >= topk:
            records = stable
            log.info(f"Stability filter: {len(records)} candidates remain")
        else:
            log.warning(f"Stability filter: Only {len(stable)} found. Showing all.")

    top = rank_candidates(records, strategy, topk)
    return top, host_info


def print_results(top, host_cif, host_info):
    print(f"\n{'═'*62}")
    print(f"  Host Material: {Path(host_cif).stem}")
    print(f"  Baseline Capacity: {host_info['capacity']:.1f} mAh/g | E_hull: {host_info['e_hull']:.4f} eV")
    print(f"{'═'*62}")
    print(f"  Top Dopant Recommendations:")
    print(f"{'─'*62}")
    for rank, r in enumerate(top, 1):
        flag = " ★ Pareto-optimal" if r.get("pareto_optimal") else ""
        print(f"  {rank}. {r['dopant']:>3} {r['concentration_pct']:>4}  →  "
              f"Capacity: {r['capacity']:6.1f} mAh/g  "
              f"E_hull: {r['e_hull']:.4f} eV{flag}")
    print(f"{'═'*62}\n")


def main():
    parser = argparse.ArgumentParser(description="Top-K dopant recommender")
    parser.add_argument("--cif",        required=True,
                        help="Path to host CIF file")
    
    # Use absolute path to the models directory relative to this script
    script_dir = Path(__file__).resolve().parent
    default_models = str(script_dir / "models")
    
    parser.add_argument("--models_dir", default=default_models)
    parser.add_argument("--topk",       type=int, default=5)
    parser.add_argument("--strategy",   default="pareto",
                        choices=["capacity", "stability", "weighted", "pareto"])
    parser.add_argument("--no_stability_filter", action="store_true")
    parser.add_argument("--out_csv",    default=None,
                        help="Optionally save results to a CSV file")
    parser.add_argument("--json",       action="store_true",
                        help="Return results as a JSON string to stdout")
    args = parser.parse_args()

    if args.json:
        # Silence all logs if JSON output is requested
        setup_logging(logging.ERROR)
        import warnings
        warnings.filterwarnings("ignore")

    top, host_info = predict_topk(
        cif_path=args.cif,
        models_dir=args.models_dir,
        topk=args.topk,
        strategy=args.strategy,
        stability_filter=not args.no_stability_filter,
    )

    if not args.json:
        print_results(top, args.cif, host_info)

    if args.out_csv:
        pd.DataFrame(top).to_csv(args.out_csv, index=False)
        log.info(f"Saved → {args.out_csv}")

    if args.json:
        # Print JSON to stdout for backend consumption
        print(json.dumps({
            "top": top,
            "host": host_info
        }))


if __name__ == "__main__":
    main()