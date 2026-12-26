# PakkaBill

Patram bill readings with CPU decisions: accept, review or abstain.

Development status: CPU implementation available. Model quality, latency, GPU memory
and benchmark results: **not measured**. The official hf_examples.py has been supplied.
The standalone [model gate](notebooks/01_model_gate.ipynb) is ready for a Kaggle or Colab trial.
The production loader awaits the returned gate_report.json.

From this directory on this PC:

    .\.venv\Scripts\python.exe -m pytest -q

For a new environment with uv:

    uv venv --python 3.12 .venv
    uv pip install --python .venv -r requirements.txt -e .

After genuine development readings and separate scoring labels exist:

    .\.venv\Scripts\python.exe evaluate.py --from-cache --split dev

Without readings this command reports "not measured" and writes no results.
For Colab, see [COLAB_GATE.md](COLAB_GATE.md). See [DEVELOPMENT.md](DEVELOPMENT.md) for manifests, notebooks, resume and next steps.

Patram calls run only on hosted Kaggle or Colab GPUs. Test evaluation and freeze-v1 are reserved for the user.
This repository has not been published.

AI assistance was used to implement and test the code. Code: Apache-2.0.
Dataset and model credits are in [NOTICE](NOTICE). No dataset or model quality claim is made.
