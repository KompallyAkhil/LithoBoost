# LithoBoost: M3GNet-Powered Dopant Optimization

**LithoBoost** is a production-grade materials discovery tool that predicts the electrochemical performance of doped lithium-ion battery cathodes. Built on the **M3GNet** Graph Neural Network (GNN), LithoBoost identifies optimal dopant chemistries across **single, dual, and ternary co-doping** strategies — maximizing specific capacity (mAh/g) while ensuring thermodynamic stability (E_hull).

> **v2 Pipeline** — The current production system uses `inference_v2.py` + `train_v2.py` with `models_v2/`. The legacy `predict.py` / `train.py` files are retained for reference only.

---

## 🚀 Key Features

- **3-Mode Combinatorial Screening**: Evaluates Single, Dual, and Ternary co-doping in one pass.
- **Structured JSON Output**: Clean, nested JSON with per-category rankings and a global `top_recommendation`.
- **Host Baseline Comparison**: Pristine (undoped) prediction included automatically for Δ capacity comparison.
- **Stability Tracking**: Energy above hull (E_hull) predicted for every candidate via dual-head MLP.
- **Scoring**: Composite `score = capacity − score_w × e_hull` ranks all candidates globally.
- **FastAPI Integrated**: Production endpoint `/predict_dopants` in `backend/main.py` exposes this pipeline via multipart CIF upload.
- **High-Throughput**: ~500+ combinations evaluated per CIF in seconds on CPU.

---

## 📁 Repository Structure

```
m3gnet_dopant_predictor/
├── inference_v2.py        # ✅ Production inference engine (use this)
├── train_v2.py            # ✅ Production training script (use this)
├── models_v2/
│   ├── best_model.pt      # Fine-tuned M3GNet dual-head weights
│   ├── scaler_cap.pkl     # LogStandardScaler for capacity
│   ├── scaler_ehull.pkl   # LogStandardScaler for E_hull
│   └── metadata.json      # Vocab, sweep levels, test metrics, split sizes
├── predict.py             # Legacy — single dopant only (deprecated)
├── train.py               # Legacy training script (deprecated)
├── models/                # Legacy model weights
└── README.md
```

---

## 🛠️ Installation & Setup

### Prerequisites
- **OS**: Linux (Ubuntu 20.04+)
- **Python**: 3.10
- **CUDA**: Optional (CPU inference supported)

### Environment Setup

```bash
# Create conda environment
conda create -n m3gnet python=3.10 -y
conda activate m3gnet

# Install PyTorch (CPU or CUDA)
pip install torch==2.1.2 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install DGL
pip install dgl==2.1.2+cu121 -f https://data.dgl.ai/wheels/cu121/repo.html

# Install materials + ML stack
pip install matgl==1.1.2 pymatgen pandas numpy scikit-learn joblib
```

---

## 📊 Training (v2)

### 1. Prepare Dataset

Your CSV must have columns: `cif_path`, `dopant` (comma-separated for multi-dopant), `doping_level` (space-separated), `capacity_mAhg`, `energy_above_hull_eV`.

### 2. Run Training

```bash
python train_v2.py \
    --csv data/training_data.csv \
    --cif_dir cif_files/ \
    --epochs 100 \
    --batch_size 32 \
    --lr 1e-3 \
    --out models_v2/
```

Training outputs saved to `models_v2/`:
- `best_model.pt` — best checkpoint by validation loss
- `scaler_cap.pkl` — capacity scaler
- `scaler_ehull.pkl` — E_hull scaler
- `metadata.json` — vocab, metrics, split sizes

> **Note**: Uses `LogStandardScaler` (log1p → StandardScaler) to handle the narrow E_hull distribution.

---

## 💻 Inference (v2)

### CLI — Structured JSON output

```bash
python inference_v2.py \
    --cif path/to/structure.cif \
    --models_dir models_v2/ \
    --topk 10 \
    --topk_per_type 5 \
    --score_w 50.0 \
    --json
```

### CLI — Human-readable table output (default)

```bash
python inference_v2.py \
    --cif path/to/structure.cif \
    --models_dir models_v2/
```

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--cif` | required | Path to host crystal CIF file |
| `--models_dir` | `models_v2/` | Directory with trained weights |
| `--topk` | `10` | Global top-K combined candidates |
| `--topk_per_type` | `5` | Top-K per category (single/dual/ternary) |
| `--score_w` | `50.0` | Weight for E_hull penalty in scoring |
| `--json` | flag | Output structured JSON instead of table |

---

## 📦 JSON Output Schema

```json
{
  "status": "success",
  "host": "LiNbO3",
  "structure_info": { "sites": 10, "volume_A3": 318.4, "spacegroup": 167 },
  "pristine_cap_mAhg": 51.6,
  "dopant_vocab": ["Al", "Co", "Fe", "Mg", "Mn", "Ni", "Ti", "Zr"],
  "sweep_levels": [0.02, 0.05, 0.1],
  "total_combinations": 504,
  "combined_topk": {
    "showing_top": 10,
    "top": [{ "combo_type": "ternary", "doping_strategy": "Co+Mn+Ni — Ternary co-doped",
              "dopants": "Co, Mn, Ni", "concentration_pct": "Co: 10.0%, Mn: 10.0%, Ni: 10.0%",
              "concentrations": {"Co": 10.0, "Mn": 10.0, "Ni": 10.0},
              "capacity_mAhg": 82.4, "practical_capacity": "~82 mAh/g",
              "energy_above_hull_eV": 0.00773, "delta_vs_pristine_pct": "+59.69%", "score": 82.0 }]
  },
  "single_dopant":   { "total_combinations": 24, "showing_top": 5, "top": [...], "best": {...} },
  "dual_codoped":    { "total_combinations": 252, "showing_top": 5, "top": [...], "best": {...} },
  "ternary_codoped": { "total_combinations": 168, "showing_top": 5, "top": [...], "best": {...} },
  "summary": {
    "best_per_category": { "pristine": {...}, "single": {...}, "dual": {...}, "ternary": {...} },
    "top_recommendation": { "...", "note": "Pristine baseline = 51.6 mAh/g" }
  }
}
```

---

## 🔌 API Integration (Backend)

The production backend (`backend/main.py`) exposes two endpoints:

### `POST /predict_dopants`
Upload a CIF file → returns full structured JSON.

```bash
curl -X POST http://localhost:8000/predict_dopants \
  -F "file=@path/to/structure.cif" \
  -F "topk=10" \
  -F "topk_per_type=5"
```

### `GET /dopant_info`
Returns model metadata (vocab, sweep levels, test metrics) for UI pre-population.

```bash
curl http://localhost:8000/dopant_info
```

### Backend Config (`main.py`)

```python
DOPANT_PYTHON_V2        = "/usr/bin/python3.10"   # interpreter
DOPANT_PREDICTOR_DIR    = Path("/path/to/m3gnet_dopant_predictor")
DOPANT_MODELS_DIR       = DOPANT_PREDICTOR_DIR / "models_v2"
DOPANT_INFERENCE_SCRIPT = DOPANT_PREDICTOR_DIR / "inference_v2.py"
```

Override the python interpreter at runtime:
```bash
DOPANT_PYTHON_V2=/usr/bin/python3.10 uvicorn main:app --reload
```

---

## 📈 Technical Performance (v2 — Test Set)

| Metric | Value |
|---|---|
| **Capacity R²** | **0.875** |
| **Capacity MAE** | **21.5 mAh/g** |
| **Stability R² (E_hull)** | **0.462** |
| **Stability MAE (E_hull)** | **0.018 eV/atom** |
| **Training Samples** | **54,944** |
| **Dopant Vocabulary** | **8 elements** (Al, Co, Fe, Mg, Mn, Ni, Ti, Zr) |
| **Concentration Sweep** | **2%, 5%, 10%** |

---

## 🖥️ Frontend (LithoBoost UI)

The React frontend at `/var/www/html/crystalparadigm/src/pages/LithoBoost.tsx` consumes the `/predict_dopants` endpoint and renders:

- **Top Recommendation Banner** — best candidate with capacity and Δ pristine
- **4-Tab Interface** — Combined / Single / Dual / Ternary results
- **Best-Per-Category Summary** — side-by-side comparison across doping modes
- **Model Insights** — training stats and architecture details

---

## 📜 License & Citation

LithoBoost v2 is built upon the **M3GNet** universal potential (MatGL) and the **CrystalParadigm** platform. Please cite the original M3GNet paper and this repository if used in academic research:

- Chen, C. & Ong, S.P. *A universal graph deep learning interatomic potential for the periodic table.* Nature Computational Science 2, 718–728 (2022).