"""
M3GNet Multi-Dopant Predictor — Inference Script (v2)
======================================================
Sweeps all single / dual / ternary dopant combinations for a given CIF
and ranks them by predicted (capacity - 50 * energy_above_hull) score.

All dopant vocabulary, sweep levels, and model configuration are read
from the metadata.json saved during training — nothing is hardcoded.

Usage:
    python inference_v2.py --cif CoLiO2.cif --models_dir models_v2/
    python inference_v2.py --cif CoLiO2.cif --models_dir models_v2/ --json
    python inference_v2.py --cif CoLiO2.cif --models_dir models_v2/ --topk 20
"""

import sys, os, json, warnings, itertools, logging, argparse
from pathlib import Path

os.environ["MATGL_DEFAULT_BACKEND"] = "DGL"
import matgl
warnings.filterwarnings("ignore")

import numpy as np
import torch
import joblib

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# ─────────────────────────────────────────────────────────────────
# LogStandardScaler  — MUST be defined here so joblib can unpickle
# scaler_ehull.pkl which was saved while train_v2.py was __main__.
# Both scripts run as __main__, so the class must exist in both.
# ─────────────────────────────────────────────────────────────────

from sklearn.preprocessing import StandardScaler

class LogStandardScaler:
    """
    Applies log(x + eps) before StandardScaler.fit/transform.
    Spreads ehull's tiny 0–0.0075 eV range into a learnable range.
    API is identical to sklearn.StandardScaler.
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


# ─────────────────────────────────────────────────────────────────
# Model definition (mirrors train_v2.py exactly)
# ─────────────────────────────────────────────────────────────────

class M3GNetMultiDopantPredictor(torch.nn.Module):
    def __init__(self, m3gnet_potential, n_dopants: int,
                 aux_dim: int = 4, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.potential  = m3gnet_potential
        self.n_dopants  = n_dopants

        self.energy_proj = torch.nn.Linear(1, 64)
        self.dopant_mlp  = torch.nn.Sequential(
            torch.nn.Linear(n_dopants * 2, 64),
            torch.nn.LayerNorm(64), torch.nn.GELU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(64, 64), torch.nn.GELU(),
        )
        n_pairs = n_dopants * (n_dopants - 1) // 2
        self.synergy_mlp = torch.nn.Sequential(
            torch.nn.Linear(n_pairs, 64), torch.nn.GELU(),
            torch.nn.Linear(64, 32),      torch.nn.GELU(),
        )
        trunk_in = 64 + 64 + 32 + aux_dim
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(trunk_in, hidden_dim),
            torch.nn.LayerNorm(hidden_dim), torch.nn.GELU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, 128), torch.nn.GELU(), torch.nn.Dropout(dropout / 2),
            torch.nn.Linear(128, 64),         torch.nn.GELU(),
        )
        self.head_cap   = torch.nn.Linear(64, 1)
        self.head_ehull = torch.nn.Linear(64, 1)

    def _pairwise(self, mh):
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

        energies   = self.potential(batched_g, lattices, state_attr)[0]
        if energies.dim() == 0:
            energies = energies.unsqueeze(0)
        graph_feat = self.energy_proj(energies.view(-1, 1))
        d_feat     = self.dopant_mlp(torch.cat([multihot, dop_levels], dim=1))
        s_feat     = self.synergy_mlp(self._pairwise(multihot))

        x = torch.cat([graph_feat, d_feat, s_feat, aux_feats], dim=1)
        h = self.trunk(x)
        return self.head_cap(h).squeeze(1), self.head_ehull(h).squeeze(1)


# ─────────────────────────────────────────────────────────────────
# Encoding helpers
# ─────────────────────────────────────────────────────────────────

def encode_dopants(dopants: list, levels: list,
                   all_dopants: list, d_to_idx: dict):
    n  = len(all_dopants)
    mh = np.zeros(n, dtype=np.float32)
    lv = np.zeros(n, dtype=np.float32)
    for d, l in zip(dopants, levels):
        if d and d not in ("none", "") and d in d_to_idx:
            idx     = d_to_idx[d]
            mh[idx] = 1.0
            lv[idx] = float(l)
    return mh, lv


def classify_strategy(dopants: list) -> str:
    if not dopants:
        return "Pristine (no dopant)"
    if len(dopants) == 1:
        return f"{dopants[0]} — Single-dopant"
    if len(dopants) == 2:
        return f"{'+'.join(sorted(dopants))} — Dual co-doped"
    return f"{'+'.join(sorted(dopants))} — Ternary co-doped"


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="M3GNet dopant predictor — inference on a single CIF")
    parser.add_argument("--cif",        required=True,
                        help="Path to the CIF file to analyse")
    parser.add_argument("--models_dir", default="models_v2",
                        help="Directory containing model weights and metadata.json")
    parser.add_argument("--topk",          type=int, default=10,
                        help="Number of top results in the combined table")
    parser.add_argument("--topk_per_type", type=int, default=5,
                        help="Number of top results shown per category (single/dual/ternary)")
    parser.add_argument("--score_w",    type=float, default=50.0,
                        help="Penalty weight: score = cap - score_w * e_hull")
    parser.add_argument("--json",       action="store_true",
                        help="Output results as JSON (for API use)")
    args = parser.parse_args()

    md_path = Path(args.models_dir)

    # ── Load training metadata (dopant vocab, levels, etc.) ─────
    meta_file = md_path / "metadata.json"
    if not meta_file.exists():
        sys.exit(f"ERROR: metadata.json not found in {md_path}. Run training first.")
    with open(meta_file) as f:
        meta = json.load(f)

    all_dopants   = meta["all_dopants"]          # e.g. ["Al","Co","Fe","Mg","Mn","Ni","Ti","Zr"]
    d_to_idx      = {d: i for i, d in enumerate(all_dopants)}
    sweep_levels  = meta["sweep_levels"]          # e.g. [0.02, 0.05, 0.1]
    n_dopants     = len(all_dopants)
    m3gnet_model  = meta.get("m3gnet_model", "M3GNet-MP-2021.2.8-PES")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")
    log.info(f"Dopant vocab ({n_dopants}): {all_dopants}")
    log.info(f"Sweep levels: {sweep_levels}")

    # ── Load scalers ────────────────────────────────────────────
    scaler_cap = joblib.load(md_path / "scaler_cap.pkl")
    scaler_eh  = joblib.load(md_path / "scaler_ehull.pkl")

    # ── Load M3GNet backbone ────────────────────────────────────
    pretrained = matgl.load_model(m3gnet_model)
    pretrained.calc_forces = pretrained.calc_stresses = pretrained.calc_hessian = False
    pretrained.to(device)

    element_types = (getattr(pretrained, "element_types", None)
                     or getattr(pretrained.model, "element_types", None))
    if element_types is None:
        import json as _j, pathlib as _pl
        cache_dir = _pl.Path.home() / ".cache" / "matgl" / m3gnet_model
        model_json = cache_dir / "model.json"
        if model_json.exists():
            data = _j.loads(model_json.read_text())
            element_types = (data.get("element_types")
                             or data.get("elements")
                             or data.get("args", {}).get("element_types"))

    # ── Build + load model ─────────────────────────────────────
    model = M3GNetMultiDopantPredictor(pretrained, n_dopants=n_dopants).to(device)
    model.load_state_dict(torch.load(md_path / "best_model.pt", map_location=device))
    model.eval()
    log.info("Model loaded successfully.")

    # ── Process CIF ─────────────────────────────────────────────
    from pymatgen.core import Structure
    from matgl.ext.pymatgen import Structure2Graph

    struct = Structure.from_file(args.cif)
    element_types = [str(e) for e in element_types]
    gc = Structure2Graph(element_types=element_types, cutoff=5.0)
    g, sa, _ = gc.get_graph(struct)

    lat = (torch.tensor(np.array(struct.lattice.matrix), dtype=torch.float32)
               .unsqueeze(0).to(device))

    # Spacegroup — read from structure, never hardcoded
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        sg = float(SpacegroupAnalyzer(struct).get_space_group_number())
    except Exception:
        sg = 0.0

    aux = torch.tensor([[struct.volume, struct.density, float(len(struct)), sg]],
                       dtype=torch.float32).to(device)

    log.info(f"Structure: {struct.composition.reduced_formula}  "
             f"| sites={len(struct)}  vol={struct.volume:.2f} Å³  sg={int(sg)}")

    # ── Build combo list ─────────────────────────────────────────
    combos = []
    # Pristine
    combos.append(("pristine", [], []))
    # Single
    for d in all_dopants:
        for lv in sweep_levels:
            combos.append(("single", [d], [lv]))
    # Dual
    for d1, d2 in itertools.combinations(all_dopants, 2):
        for lv1 in sweep_levels:
            for lv2 in sweep_levels:
                combos.append(("dual", [d1, d2], [lv1, lv2]))
    # Ternary
    for d1, d2, d3 in itertools.combinations(all_dopants, 3):
        for lv in sweep_levels:
            combos.append(("ternary", [d1, d2, d3], [lv, lv, lv]))

    log.info(f"Evaluating {len(combos):,} combinations …")

    # ── Inference ───────────────────────────────────────────────
    rows = []
    with torch.no_grad():
        for combo_type, dopants, levels in combos:
            mh, lv = encode_dopants(dopants, levels, all_dopants, d_to_idx)
            mh_t   = torch.tensor(mh, dtype=torch.float32).unsqueeze(0).to(device)
            lv_t   = torch.tensor(lv, dtype=torch.float32).unsqueeze(0).to(device)

            c_pred, e_pred = model([g], lat, [sa], mh_t, lv_t, aux)
            cap = float(scaler_cap.inverse_transform(
                        c_pred.cpu().numpy().reshape(-1, 1))[0][0])
            eh  = float(scaler_eh.inverse_transform(
                        e_pred.cpu().numpy().reshape(-1, 1))[0][0])

            conc_str = ", ".join(f"{d}: {l*100:.1f}%" for d, l in zip(dopants, levels)) if dopants else "–"
            rows.append({
                "combo_type":         combo_type,
                "doping_strategy":    classify_strategy(dopants),
                "common_dopants":     ", ".join(dopants) if dopants else "–",
                "concentrations":     {d: round(l * 100, 1) for d, l in zip(dopants, levels)},
                "concentration_pct":  conc_str,
                "practical_capacity": f"~{round(max(0, cap)):,} mAh/g",
                "cap_val":            round(float(max(0, cap)), 1),
                "ehull_eV":           round(float(eh), 5),
                "score":              round(float(cap - args.score_w * eh), 1),
            })

    rows.sort(key=lambda x: x["score"], reverse=True)

    # ── Compute % change vs pristine ─────────────────────────────
    pristine_rows = [r for r in rows if r["combo_type"] == "pristine"]
    pristine_cap  = pristine_rows[0]["cap_val"] if pristine_rows else None

    for r in rows:
        if pristine_cap is None or pristine_cap == 0:
            delta = 0.0
        else:
            delta = round((r["cap_val"] - pristine_cap) / pristine_cap * 100, 2)
        r["delta_pct"]      = delta
        r["delta_pct_str"]  = ("+0.00%" if delta == 0
                               else f"+{delta:.2f}%" if delta > 0
                               else f"{delta:.2f}%")

    # ── JSON output ─────────────────────────────────────────────
    if args.json:

        def _row_json(r):
            """Serialize a result row for JSON — clean field names, no internals."""
            return {
                "combo_type":            r["combo_type"],
                "doping_strategy":       r["doping_strategy"],
                "dopants":               r["common_dopants"],
                "concentration_pct":     r["concentration_pct"],
                "concentrations":        r["concentrations"],
                "capacity_mAhg":         r["cap_val"],
                "practical_capacity":    r["practical_capacity"],
                "energy_above_hull_eV":  r["ehull_eV"],
                "delta_vs_pristine_pct": r["delta_pct_str"],
                "score":                 r["score"],
            }

        def _category_section(ctype, topn):
            """Build a per-category block identical in structure to the table section."""
            sub = [r for r in rows if r["combo_type"] == ctype]
            return {
                "total_combinations": len(sub),
                "showing_top":        min(topn, len(sub)),
                "top":                [_row_json(r) for r in sub[:topn]],
                "best":               _row_json(sub[0]) if sub else None,
            }

        top = rows[0]
        best_per_cat = {}
        for ctype in ["pristine", "single", "dual", "ternary"]:
            sub = [r for r in rows if r["combo_type"] == ctype]
            if sub:
                best_per_cat[ctype] = _row_json(sub[0])

        N = args.topk_per_type
        output = {
            "status":  "success",
            "host":    struct.composition.reduced_formula,
            "cif":     Path(args.cif).name,
            "structure_info": {
                "sites":       len(struct),
                "volume_A3":   round(struct.volume, 3),
                "spacegroup":  int(sg),
            },
            "dopant_vocab":        all_dopants,
            "sweep_levels":        sweep_levels,
            "pristine_cap_mAhg":  pristine_cap,
            "total_combinations":  len(combos),
            # ── mirrors combined table ──────────────────────────
            "combined_topk": {
                "showing_top": min(args.topk, len(rows)),
                "top":         [_row_json(r) for r in rows[:args.topk]],
            },
            # ── mirrors per-category breakout tables ────────────
            "single_dopant":   _category_section("single",  N),
            "dual_codoped":    _category_section("dual",    N),
            "ternary_codoped": _category_section("ternary", N),
            # ── mirrors summary + top recommendation ────────────
            "summary": {
                "best_per_category": best_per_cat,
                "top_recommendation": {
                    **_row_json(top),
                    "note": f"Pristine baseline = {pristine_cap} mAh/g",
                },
            },
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return

    # ── Pretty table output ─────────────────────────────────────
    COL = [
        ("Type",             10),
        ("Doping Strategy",  36),
        ("Concentration",    26),
        ("Capacity",         14),
        ("Δ Pristine",       11),
        ("E_hull (eV)",      13),
        ("Score",            8),
    ]
    sep    = "+" + "+".join("-" * (w + 2) for _, w in COL) + "+"
    header = "|" + "|".join(f" {h:<{w}} " for h, w in COL) + "|"

    print(f"\n{'='*84}")
    print(f"  Host: {struct.composition.reduced_formula}  |  CIF: {Path(args.cif).name}")
    print(f"  Dopant vocab: {', '.join(all_dopants)}  |  Levels swept: {sweep_levels}")
    print(f"  Pristine capacity: {pristine_cap} mAh/g  |  "
          f"Total combinations evaluated: {len(combos):,}")
    print(f"  Showing top {args.topk}")
    print(f"{'='*84}")
    print(sep)
    print(header)
    print(sep)
    for r in rows[:args.topk]:
        vals = [r["combo_type"], r["doping_strategy"],
                r["concentration_pct"], r["practical_capacity"],
                r["delta_pct_str"], str(r["ehull_eV"]), str(r["score"])]
        line = "|" + "|".join(f" {str(v):<{w}} " for v, (_, w) in zip(vals, COL)) + "|"
        print(line)
    print(sep)

    # ── Per-category breakout tables ────────────────────────────
    def print_category_table(title: str, ctype: str, topn: int):
        sub = [r for r in rows if r["combo_type"] == ctype]
        if not sub:
            return
        W = 84
        print(f"\n{'─'*W}")
        print(f"  {title}  (top {min(topn, len(sub))} of {len(sub):,})")
        print(f"{'─'*W}")
        print(sep)
        print(header)
        print(sep)
        for r in sub[:topn]:
            vals = [r["combo_type"], r["doping_strategy"],
                    r["concentration_pct"], r["practical_capacity"],
                    r["delta_pct_str"], str(r["ehull_eV"]), str(r["score"])]
            line = "|" + "|".join(f" {str(v):<{w}} " for v, (_, w) in zip(vals, COL)) + "|"
            print(line)
        print(sep)
        b = sub[0]
        print(f"  Best: {b['doping_strategy']}  |  {b['practical_capacity']}  "
              f"Δ={b['delta_pct_str']}  E_hull={b['ehull_eV']} eV  Score={b['score']}")

    N = args.topk_per_type
    print_category_table("SINGLE-DOPANT",  "single",  N)
    print_category_table("DUAL CO-DOPED",  "dual",    N)
    print_category_table("TERNARY CO-DOPED", "ternary", N)

    # ── Overall best per category (summary) ─────────────────────
    print(f"\n{'='*84}")
    print("  SUMMARY — BEST PER CATEGORY")
    print(f"{'='*84}")
    for ctype, label in [("pristine", "PRISTINE"),
                         ("single",   "SINGLE  "),
                         ("dual",     "DUAL    "),
                         ("ternary",  "TERNARY ")]:
        sub = [r for r in rows if r["combo_type"] == ctype]
        if not sub:
            continue
        b = sub[0]
        print(f"  {label}  {b['doping_strategy']:<38}  "
              f"{b['practical_capacity']}  Δ={b['delta_pct_str']}  "
              f"E_hull={b['ehull_eV']} eV  Score={b['score']}")
    print(f"{'='*84}")

    top = rows[0]
    print(f"\n  ★ TOP RECOMMENDATION:  {top['doping_strategy']}")
    print(f"     Dopants         : {top['common_dopants']}")
    print(f"     Concentrations  : {top['concentration_pct']}")
    print(f"     Capacity        : {top['practical_capacity']}")
    print(f"     Δ vs Pristine   : {top['delta_pct_str']}  "
          f"(pristine = {pristine_cap} mAh/g)")
    print(f"     E_hull          : {top['ehull_eV']} eV")
    print(f"     Score           : {top['score']}\n")


if __name__ == "__main__":
    main()
