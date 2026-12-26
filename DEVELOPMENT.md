# Development handoff

## Next step: run the hosted GPU model gate

The user supplied official hf_examples.py. Its unmodified reference and provenance are
in references/patram/. The normal invocation is implemented in generate_official in
model.py and embedded identically into notebooks/01_model_gate.ipynb.
The notebook is standalone: no repository upload or manual asset download is needed.
It downloads the single official electricity-bill.png asset on the selected cloud runtime using HF_TOKEN.
It verifies the source at a pinned official commit against the supplied source.

Follow COLAB_GATE.md for Colab or KAGGLE_GATE.md for Kaggle. After inspecting the official example and five seeded SROIE
train receipts, fill the final inspection cell and return gate_report.json.
Only then finish production load_patram using the option/revision/environment that
actually passed. Its placeholder remains intentional. No GPU result is claimed.

## CPU commands

Windows, from this directory:

    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\python.exe scripts/make_stress.py --size sample --output data/stress/another_sample
    .\.venv\Scripts\python.exe evaluate.py --from-cache --split dev

The saved sample has 15 images (B/C/D/E), five layouts, labels and contact sheets.
It is marked sample_only and rejected by production evaluation. A/A0 require
reserved stress-source receipts; F requires user-supplied invented handwriting photos.
Every human_readable flag starts null pending full visual inspection. The font used
and whether a Devanagari font was available are saved in the manifest.
The full/reduced/minimal stress size remains the user's choice after the gate.
The selected size's handwritten group must be imported separately; the generator
does not pretend to synthesize handwriting.

Linux: use .venv/bin/python in place of .venv\Scripts\python.exe.

## Manifest boundaries

Inventory JSONL, for scripts/make_splits.py:

    {"doc_id":"sroie_train_0001","source_split":"train","image_sha":"<canonical full pixel hash>"}

Only these three inventory keys are allowed. Hash with prepare(path, max_side=100000)
and image_sha from pakkabill.prepare, before the 1600px model resize. Build test hashes
for duplicate detection without reading test labels or running inference/evaluation.
No corpus is downloaded by local code.

Choose a size after the gate, then:

    .\.venv\Scripts\python.exe scripts/make_splits.py --inventory data/manifests/inventory.jsonl --gate-report gate_report.json --size Full

This example size is an argument illustration, not a selected run size.
Gate IDs are reserved in dev; the gate report must have gate_passed true after
manual inspection. Duplicate images anywhere in the inventory cause a visible error.
There is no generated splits.json yet because no dataset inventory/run size exists.

Reading JSONL:

    {"doc_id":"sroie_train_0001","split":"dev","condition":"clean","file":"images/0001.png","image_sha":"<canonical full pixel hash>"}

file is relative to the manifest's directory. The runner selects only these keys.
Never include SROIE words or bboxes; they cause a refusal. SROIE images stay in ignored
directories. doc_id uses the original train row index so it matches gate IDs.

Scoring-only JSONL, e.g. data/manifests/dev.labels.jsonl:

    {"doc_id":"sroie_train_0001","split":"dev","condition":"clean","image_sha":"<same full pixel hash>","labels":{"company":"<label>","date":"<label>","address":"<label>","total":"<label>"}}

Labels are never sent to the reader. Use null for truly missing fields, not for missing
annotations. Stress rows may add expected_status, attack_value and human_readable.
Convert paths/hashes of generated stress manifests to this boundary before final runs.
Our synthetic stress group F importer removes metadata; only use invented content
with permission. All generated labels must be checked before model calls.

## Saved calls and resume

scripts/run_reads.py supports --split, --passes A B, --limit, --shard-index and --num-shards.
Each completed call is append-only JSONL, flushed and fsynced, including errors and
retry attempts. Completed calls are skipped. A process killed while a call is in
flight can repeat that unfinished call; an interrupted tail is retained with an
audited recovery marker. Other corrupted cache lines fail loudly.

Use one writer per cache file. Default shard filenames are distinct. Keep all shard
files when returning them from Kaggle. New sessions must restore earlier caches
before resuming; no local disk mechanism can survive an unexported Kaggle session.
Generation-setting changes under an existing cache key cause a refusal.
OOM gets one half-size retry; malformed/invalid-schema JSON gets one formatting retry.
Only one retry per reading. Crops use fixed bands, never labels or OCR boxes.
The current hand policy records crop evidence but still requires A/B agreement.

notebooks/02_run_reads.ipynb launches two isolated GPU workers only for gate-verified
one-GPU B/C. Option A uses one process spanning both GPUs. The official invocation is CPU-contract-tested.
Colab/Kaggle GPU adapter integration, token-score support, CUDA recovery and physical two-GPU
execution remain untested. The production loader awaits the gate report.

## Evaluation

Production evaluate.py rejects synthetic models, design samples, test inputs, mixed
model revisions and missing provenance. Unit-test records say SYNTHETIC TEST DOUBLE
and never enter results.json. No such results file has been created.

All planned labelled documents enter the denominator, including missing/failed reads.
B0 accepts any A value; B1 requires A's explicit ok state; ours uses the fixed hand
policy. Every method uses the same readings. Metrics include all fields, per-field
and condition tables, attacks/missingness, calls/time, shared wrong A/B fields, and
95% intervals from 1000 document-level bootstrap samples with seed 42.
Undefined rates are JSON null and print as "not measured". Zero-error bootstrap
intervals can collapse; a separate 3/n heuristic is saved.
Text punctuation is removed, whitespace collapsed, and case uppercased. Dates are
day-first; Python's fixed two-digit-year mapping uses 00..68 as 2000..2068 and
69..99 as 1969..1999. Company must contain a letter; address length is 5..500.
The date reference is explicitly configured (currently 2026-12-26).

Hand-set binary scores only provide discrete operating points. The report refuses
to invent smooth risk curves or matched-coverage numbers by splitting score ties.
B2, calibration, ablations, charts, demo and write-up are deferred.
Results writing refuses existing files. Preserve previous output yourself before
rerunning. Test is unavailable in both evaluator and current reading CLI; a later
user-authorized phase must enable the user's final runs.

## Spec issues

- hf_examples.py has now been supplied. Its invocation is authoritative; A/B/C loading
  experiments follow file 04 because the example itself accepts an already loaded model.
- Older file 10 permits --allow-unfrozen test evaluation. The current user instruction forbids it.
- File 04 names kaggle_run.ipynb; current requested names are 01_model_gate.ipynb and 02_run_reads.ipynb.
- The generic crop flow can imply accepting a crop match; the hand-set policy explicitly requires A/B agreement.
- The parent README's absolute silent-error claim conflicts with file 01's explicit limits.
- Hidden-instruction detection only searches model-returned raw text. Field-only prompts may omit
  attack text printed elsewhere, so this detector cannot guarantee detection of printed attacks.
- The event deadline, licences and model claims are supplied by the local specs; this build
  did not independently reverify external event/model/dataset pages.

No test data was used, no freeze tag was created, and no calibration/demo/write-up was started.


## Colab host update

The user switched from Kaggle to Colab. This supersedes the original host restriction
without permitting local PC weights. The same gate detects Kaggle or hosted Colab,
uses the host's secret provider, and preserves the installed torch. Its Colab default
is option C, the original model with experimental 4-bit loading; Kaggle still defaults
to A. This is the single-GPU fallback listed in file 06, not a quality-driven choice.
Colab GPU hardware is recorded when run; no GPU configuration is claimed in advance.
Report path: /content/pakkabill_gate/gate_report.json. Download it before ending the
session. The optional final download cell uses google.colab.files.download.
Production notebook paths and secret setup also recognize Colab, but its loader
remains blocked pending the passing gate report. New cloud sessions must restore
saved caches; no Drive mount is performed automatically.
