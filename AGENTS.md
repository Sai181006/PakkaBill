# PakkaBill agent rules

Read every Markdown spec in the parent folder first. 04_ARCHITECTURE.md controls names, formats and decisions; 07_EVALUATION_PLAN.md controls metrics and splits. Report conflicts. Do not edit numbered specs except ../12_PROJECT_LOG.md.

- Deadline: 28 Dec 2026, 11:59 PM IST. Build only the requested scope. No calibration, demo or write-up yet.
- Windows CPU locally, pathlib throughout. Patram only on hosted Kaggle or Colab GPUs; the user explicitly switched to Colab. Never download weights locally.
- hf_examples.py is the only authority for Patram calls. If missing, report the blocker and do not invent calls.
- Never invent measurements: use "not measured". Fake model records must be marked synthetic and rejected by results.json and README paths.
- Never use SROIE words or bboxes as input, crop coordinates, or features. Labels are scoring-only.
- Never use test for prompts, rules or thresholds. Never evaluate test or create freeze-v1; only the user does both. Do not implement a bypass.
- Read HF_TOKEN only from environment, Kaggle Secrets or Colab Secrets. Never write, print or commit it.
- Decimal for money; seed 42; do_sample=False.
- Record errors; never hide exceptions or weaken/skip failing tests.
- .gitignore is created first. Never commit weights, SROIE images, .env, virtualenv or generated read caches.
- Save after every model call, resume safely, include exact revision and all required provenance.
- Commit locally after each working step. Never push, publish, delete user files, or send messages.
- Hand-set policy only: accept if A and B agree, A explicitly says ok, no failed rule and no hidden instruction flag. Crop corroboration does not override A/B disagreement.

Test command (from this repo): `.venv\Scripts\python.exe -m pytest -q` (Linux: `.venv/bin/python -m pytest -q`).

## Layout

config.yaml; requirements.txt; pyproject.toml; evaluate.py; prompts/{read_a,read_b,crop_top,crop_bottom}.txt; src/pakkabill/{model,cache,prepare,parse,normalise,rules,signals,decide,metrics}.py; scripts/{make_splits,make_stress,run_reads}.py; notebooks/{01_model_gate,02_run_reads}.ipynb; data/{splits.json,stress,manifests}; outputs/{reads,decisions,results.json}; tests/. Deferred: calibrate.py, demo.py, make_charts.py, write-up. LICENSE and NOTICE are metadata.

## Official source and gate handoff

The user supplied hf_examples.py. Its unchanged reference is references/patram/hf_examples.py with provenance.json. generate_official in model.py implements its single-image ask convention; the standalone gate embeds the same CPU-tested function. notebooks/01_model_gate.ipynb is ready for a hosted Kaggle/Colab trial; GPU success is not measured. Follow KAGGLE_GATE.md. Keep production load_patram blocked until the user returns a successful gate_report.json. Gate reports embed SROIE train images and must stay out of Git.


## Colab steering

The user said they are running in Colab. This overrides the original Kaggle-only host restriction. Keep the local PC CPU-only. The gate detects its host, defaults to C on Colab and A on Kaggle, and preserves the preinstalled torch. Colab uses userdata.get through load_hf_token and writes /content/pakkabill_gate/gate_report.json. Kaggle behavior remains available. Production loading still waits for real gate evidence.
