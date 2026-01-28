# H-STGAT: Heterogeneous Spatio-Temporal Graph Attention Network
Implementation of Phase 2 for Smart Grid Fault Prediction using Satellite Fusion.

## 🚀 Project Overview
This project implements a GNN-based framework to predict electrical grid faults by integrating physical grid measurements with geospatial environmental context (Sentinel-2 imagery).

## 📂 Structure
- `src/`: Core logic (simulation, model, training, visualization).
- `configs/`: Centralized parameters in `config.yaml`.
- `results/`: Output figures and metric tables.
- `data/`: Raw and processed datasets.

## 🛠️ Setup
1. Create virtual environment: `python -m venv .venv`
2. Install dependencies: `pip install -r requirements.txt`
3. Run pipeline: `python main.py`

## 📊 Key Results
- **Phase A**: Fusion Evidence (Topology Overlay).
- **Phase B**: Predictive Lead-Time (15+ mins early warning).
- **Phase C**: Interpretability (SHAP & T-SNE).
- **Phase D**: Benchmarking (H-STGAT vs CNN-LSTM).

## 🎓 Research Article Reference
This code accompanies the research objective of demonstrating cross-modal attention in heterogeneous spatio-temporal graphs for resilient infrastructure.