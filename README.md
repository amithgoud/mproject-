# SeamGuard-Omni

**Research draft by Amith Gouda** · [Read the paper (PDF)](paper/IEEE/SeamGuard_IEEE.pdf) · [Editable Word file](paper/IEEE/SeamGuard_IEEE.docx) · [Paper and supporting data (ZIP)](paper/IEEE/SeamGuard_IEEE_Package.zip)

Start with the [illustrated project guide](SEAMGUARD_PROJECT_GUIDE.md) for a walk-through of the six screens, data, models, research background, benchmarks and limitations.

Garment sewing defect decision-support project with a Streamlit console, tabular risk models, telemetry and vision analysis, uncertainty estimation, causal analysis, and manual retrieval.

The application provides advice and does not write to machines. Most evaluation data is synthetic; see [the handoff](docs/HANDOFF.md) for results and limitations.

## Run locally

No model training is required. The app's trained checkpoints, synthetic sample data, manual retrieval index, and result tables are included. Install Git LFS and Python 3.12, then:

```powershell
git lfs install
git clone https://github.com/amithgoud/mproject-.git
cd mproject-
git lfs pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
.venv\Scripts\python.exe scripts/check_inference.py
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The PyTorch command above is for NVIDIA CUDA 12.8. For CPU use `--index-url https://download.pytorch.org/whl/cpu` instead. On Linux/macOS, use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

Git LFS is required: GitHub's source ZIP contains pointers instead of the large model files. The core console, telemetry, and vision use bundled weights without downloading pretrained backbones. Manual Copilot downloads its upstream pretrained embedding, reranking, NLI, ColPali, and Qwen models from Hugging Face on first use; this is downloading, not training. Internet access and substantial disk space are needed for that first use. The existing full GPU Copilot used about 20 GB VRAM; CPU uses the existing extractive answer fallback. You can explicitly set `HF_HUB_OFFLINE=1` after the upstream models have been cached.

`requirements-inference.txt` records the runtime package versions used with the serialized checkpoints. `requirements.txt` covers the wider training project. Training datasets, experiment caches, unused large-model campaigns, virtual environments, and local reference papers are not required to run the app and remain excluded.

## Project layout

- `app/`: Streamlit application and views
- `src/`: models, inference, and shared utilities
- `pipelines/`: data preparation, training, and evaluation
- `configs/`: experiment and model settings
- `scripts/`: campaign monitoring utilities
- `tests/`: automated checks
- `docs/`: handoff, UI notes, and experiment documentation

See [the project blueprint](SEAMGUARD_OMNI_PROJECT_BLUEPRINT.md) for the original design.
