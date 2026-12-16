# SeamGuard-Omni

Garment sewing defect decision-support project with a Streamlit console, tabular risk models, telemetry and vision analysis, uncertainty estimation, causal analysis, and manual retrieval.

The application provides advice and does not write to machines. Most evaluation data is synthetic; see [the handoff](docs/HANDOFF.md) for results and limitations.

## Run locally

The existing development environment uses Python 3.12. Install an appropriate PyTorch build for your hardware and the dependencies in `requirements.txt`, then run from the project root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The console requires generated data and model artifacts. These, virtual environments, downloaded model weights, and local reference PDFs are excluded from Git. A fresh clone needs the artifacts restored or regenerated before model inference will work. See the reproduction sequence in [docs/HANDOFF.md](docs/HANDOFF.md) and the settings in `configs/`.

## Project layout

- `app/`: Streamlit application and views
- `src/`: models, inference, and shared utilities
- `pipelines/`: data preparation, training, and evaluation
- `configs/`: experiment and model settings
- `scripts/`: campaign monitoring utilities
- `tests/`: automated checks
- `docs/`: handoff, UI notes, and experiment documentation

See [the project blueprint](SEAMGUARD_OMNI_PROJECT_BLUEPRINT.md) for the original design.
