"""Build notebooks/06_challenge_run.ipynb: the frozen reading code on the challenge bills. CPU only."""
import json
from scripts import build_reading_notebook as base

OUTPUT = base.ROOT / 'notebooks/06_challenge_run.ipynb'
INTRO = '''# PakkaBill: challenge bills

Reads the harder Indian-style bills, and the handwritten ones if they are in the input file. No cell needs editing.

**Kaggle:** Accelerator = GPU T4 x2, Internet = on, Add-ons → Secrets → tick `HF_TOKEN`.
Add Input → Upload → New Dataset → choose `pakkabill_challenge_input.zip` → Create, and check it appears under Input.
Then Save Version → Save & Run All (Commit). Download `pakkabill_challenge.zip` from the Output tab.
To continue a stopped run, attach its output with Add Input and run again.

The reading code, prompts and settings are the frozen version 1. Nothing is scored here.
'''
SETUP = base.SETUP.replace('PakkaBill_final', 'PakkaBill_challenge').replace('/content/pakkabill_results', '/content/pakkabill_challenge_results')
DATA = '''import zipfile
INPUT = Path("/kaggle/input") if ON_KAGGLE else Path("/content/challenge_input")
if not ON_KAGGLE and not INPUT.exists():
    from google.colab import files
    INPUT.mkdir()
    for name, data in files.upload().items():
        (INPUT / name).write_bytes(data)
found = sorted(INPUT.rglob("challenge.reads.jsonl"))
if not found:   # Kaggle normally unpacks the zip by itself
    for archive in INPUT.rglob("*challenge_input*.zip"):
        zipfile.ZipFile(archive).extractall(TEMP / "challenge_input")
    found = sorted((TEMP / "challenge_input").rglob("challenge.reads.jsonl"))
if len(found) != 1:
    raise RuntimeError(f"Found {len(found)} input files. Attach pakkabill_challenge_input.zip once, with Add Input > Upload.")
DATA_DIR = found[0].parent
manifest = [json.loads(line) for line in found[0].read_text(encoding="utf-8").splitlines()]
missing = [r["file"] for r in manifest if not (DATA_DIR / r["file"]).is_file()]
if missing:
    raise RuntimeError(f"{len(missing)} images are missing, such as {missing[0]}")
print(len(manifest), "bills ready")
'''
READ = '''from scripts.run_reads import run_reads
from pakkabill.cache import ReadCache
output = SAVE / "reads" / "challenge.jsonl"
run_reads(manifest, model, output, "stress", ("A", "B"), None, 0, 1, config["prepare"]["max_side"], CODE / "prompts", DATA_DIR,
          {"seed": 42, "do_sample": False, "max_new_tokens": config["model"]["max_new_tokens"], "output_scores": True})
records = ReadCache(output).records
print("ALL READINGS SAVED:", len(records), "| errors:", sum(r["error"] is not None for r in records),
      "| with confidence:", sum(bool(r.get("tokens")) for r in records))
'''
PACK = '''if ON_KAGGLE:
    shutil.make_archive("/kaggle/working/pakkabill_challenge", "zip", SAVE)
    print("Done. Download pakkabill_challenge.zip from the Output tab and send it back in the chat.")
else:
    archive = shutil.make_archive("/content/pakkabill_challenge_download", "zip", SAVE)
    from google.colab import files
    files.download(archive)
    print("Downloaded. Send the zip back in the chat.")
'''

def notebook():
    book = base.notebook()
    cells = {c['id']: c for c in book['cells']}
    for name, text in (('intro', INTRO), ('setup', SETUP), ('data', DATA), ('read', READ), ('pack', PACK)):
        cells[name]['source'] = text.splitlines(keepends=True)
    return book

if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(OUTPUT, OUTPUT.stat().st_size, 'bytes')
