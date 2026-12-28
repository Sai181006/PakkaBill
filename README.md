# PakkaBill

**Reads a bill with Patram, accepts only the fields it can stand behind, and sends the rest to a person with a reason.**
Entry for the BharatGen Patram Innovision Hackathon, Track 3: zero silent errors.

For each of company, date, address and total, PakkaBill decides: **accept**, **review** or **abstain** (not on the bill).

## Results

150 benchmark receipts (600 fields) that were never used to set a rule or threshold.

| Method | Fields accepted | Wrong among them | Error rate (95% range) |
|---|---|---|---|
| Accept everything | 600 (100%) | 52 | 8.7% (6.3 to 11.2) |
| Patram's confidence alone, strict | 318 (53%) | 9 | 2.8% (1.0 to 5.1) |
| **PakkaBill, strict** | **311 (52%)** | **4** | **1.3% (0.3 to 2.9)** |
| Patram's confidence alone, balanced | 483 (81%) | 22 | 4.6% (2.7 to 6.5) |
| **PakkaBill, balanced** | **495 (83%)** | **20** | **4.0% (2.2 to 5.8)** |

![Error rate against share of fields accepted](docs/trade_off.png)

Neither mode accepted a wrong date or a wrong total. In balanced mode 75 of the 150 bills needed no person at all:
65 of them were fully right and 10 had at least one wrong company or address.
Stress set (110 degraded and invented bills): strict accepted 287 of 440 fields, 4 wrong (1.4%).
Cost: 2.2 Patram calls and about 24 seconds per bill on one T4 GPU.

**[Watch the video (under 3 minutes)](docs/PakkaBill_video.mp4)**. Receipts shown: SROIE, CC BY 4.0; the others are invented.

Two-page write-up: [docs/PakkaBill_writeup.pdf](docs/PakkaBill_writeup.pdf)

## See it

Download the repository and open `demo/index.html` in a browser, then press **Play the story** and use the arrow keys. It replays Patram's saved answers with the frozen rules; no model runs.
Benchmark receipts appear without their pictures there. To rebuild it: `python -m scripts.build_demo`.

## Get a spreadsheet

    python -m scripts.export_csv --reads results/reads/challenge.jsonl --output bills.csv

One row per field: value, status, what Patram read and the reason. A field that still needs a person has an empty value,
so an unchecked number cannot be copied by mistake. The demo has the same thing under **Download spreadsheet**.

## Check our numbers (no GPU, about a minute)

Needs Git and Python 3.11 or newer. Use `git clone`, not a zip download: the check needs the `freeze-v1` tag.

    git clone https://github.com/Sai181006/PakkaBill.git
    cd PakkaBill
    python -m pip install -e .
    python evaluate.py --verify

This recomputes every published number from Patram's saved raw answers in `results/reads` and compares it with
`results/*_results.json`. It prints MATCHES or lists each difference, and writes nothing.
To rebuild the scorer from its calibration receipts: `python -m scripts.calibrate --reads results/reads --output my_scorer.json`.

To run Patram again, open `notebooks/05_final_run.ipynb` on Kaggle (GPU T4 x2, `HF_TOKEN` secret, access to the gated model).

## How it works

1. Patram1.5-7B reads the whole bill twice, with two differently worded prompts.
2. If the readings disagree, it reads that part of the bill again, closer up.
3. Rules check formats, future dates, subtotal + tax = total, cash - change = total. Instruction-like words that Patram copies into its answer are flagged; ones it leaves out cannot be.
4. The probability Patram gave its least certain word piece becomes a signal, together with the runner-up it nearly wrote.
5. A failed check always goes to a person. Otherwise a small logistic score must pass a threshold fixed in advance.

Patram is the only model that reads the bill. "Patram was only 33% sure" means the model gave that word piece a probability of 0.33;
it is not a 33% chance that the field is right.

## What it does not do well

- **Strict mode sends about half the fields to a person,** and accepts only 17 of 150 addresses. Only 8 of 150 bills passed strict mode with no person at all.
- **All 4 strict errors are company names.** Two are shop names where the answer key has the registered company, one is a typo in the key, one includes the registration number.
- **The lead over Patram's confidence alone is small** in strict mode and unclear in balanced mode.
- **52 slightly overstates Patram's misreadings:** at least 3 are correct dates in a format our frozen rules do not know.
- **The first missing-field and planted-text tests were too easy:** accepting everything passed them too. So we made harder ones.
- **On 30 harder, invented Indian GST bills PakkaBill did not clearly help** (made after the freeze; 10 bills in 3 versions, 120 fields).
  Patram read every field right on the clean and planted-note bills, so PakkaBill's reviews there were unnecessary.
  Where a field was missing, Patram filled in 6 of 10, once working out a total that was not printed. PakkaBill stopped 4 of the 6 and wrongly accepted 2.
  Overall: accept everything 116 accepted, 7 wrong (6.0%); balanced 70, 3 wrong (4.3%); strict 49, 3 wrong (6.1%).
- **Our tax check does not suit many Indian bills:** it failed 13 correct totals because CGST and SGST were listed separately and only one was counted.
- The main benchmark is Malaysian and in English. We have not tested real Indian bills.

## How we kept the test honest

- Rules, prompts, scorer and thresholds were fixed on training receipts. Duplicate receipts across splits were removed.
- The test receipts were read once. **The tag `freeze-v1` was created after that reading run but before any scoring;**
  the code inside the run's notebook has the same SHA-256 hashes as the tagged code.
- `evaluate.py` refuses to score the test receipts if `src`, `prompts` or `config.yaml` differ from the tag.
- Before publishing, internal working notes were removed from the last commits. That changed their IDs: the freeze commit recorded in the results as
  `5b2a873` is `freeze-v1` here. Its date, `src`, `prompts` and `config.yaml` are unchanged.
- Added after the freeze: this check mode, the comparison marked `*` in its output, and the 30 Indian-style bills (`challenge`). None changes a version 1 decision.

## Layout

`evaluate.py` the one evaluation script | `src/pakkabill` rules and scoring | `prompts` | `results` saved readings and published results |
`demo` replay page | `docs` charts | `data/manifests` labels | `data/stress`, `data/challenge` our own test bills | `notebooks` GPU runs | `tests` run with `python -m pytest -q`

## Credits

Model: BharatGen, [Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B). Weights are not included.
Benchmark: ICDAR 2019 SROIE, from [jsdnrs/ICDAR2019-SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), CC BY 4.0. Its image files are not included; a few receipts appear in the video.
Code: Apache-2.0. AI assistants were used for code, testing, research and drafting. See [NOTICE](NOTICE).
