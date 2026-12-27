"""Build notebooks/05_final_run.ipynb (Kaggle or Colab) with the reading code embedded. CPU only."""
from pathlib import Path
import base64, io, json, zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'notebooks/05_final_run.ipynb'
FILES = sorted([*ROOT.glob('src/pakkabill/*.py'), *ROOT.glob('prompts/*.txt'), ROOT / 'config.yaml',
                ROOT / 'src/pakkabill/scorer.json', ROOT / 'data/splits.json',
                *(ROOT / 'scripts' / n for n in ('__init__.py', 'make_splits.py', 'run_reads.py', 'cloud_session.py', 'make_stress.py'))])

def bundle():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in FILES:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 12, 26, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes().replace(b'\r\n', b'\n'))
    return base64.b64encode(stream.getvalue()).decode()

INTRO = '''# PakkaBill: final run

Reads the 150 reserved test receipts, then the 110 stress images. **Run it only after creating the Git tag `freeze-v1`.**
No cell needs editing.

**Kaggle:** Accelerator = GPU T4 x2, Internet = on, Add-ons → Secrets → attach `HF_TOKEN`.
Then Save Version → Save & Run All (Commit). Download `pakkabill_final.zip` from the Output tab.
To continue a stopped run, or add handwritten bills, attach the earlier output with Add Input and run again.

**Colab:** T4 GPU, Notebook access for `HF_TOKEN`, Run all, approve Google Drive.

Nothing is scored here. Keep the notebook private: its output contains benchmark receipt images.
'''
SETUP = '''USE_DRIVE = True      # Colab only
import importlib.metadata, json, os, shutil, subprocess, sys
from pathlib import Path
os.environ["USE_TF"] = "0"       # Patram needs only PyTorch
ON_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and Path("/kaggle").is_dir()
if ON_KAGGLE:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # the 4-bit model was verified on one T4
import torch
if not torch.cuda.is_available():
    raise RuntimeError("No GPU. Kaggle: Settings > Accelerator > GPU T4 x2. Colab: Runtime > Change runtime type > T4 GPU.")
if "P100" in torch.cuda.get_device_name(0):
    raise RuntimeError("This is a P100. Choose GPU T4 x2: the setup was verified on a T4.")
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
if importlib.metadata.version("torch") != "2.14.1+cu130":
    print("NOTE: torch differs from the gate run (2.14.1+cu130). It is recorded with every reading.")

TEMP = Path("/kaggle/temp" if ON_KAGGLE else "/content")   # large files, not kept
SAVE = Path("/kaggle/working/PakkaBill_final" if ON_KAGGLE else "/content/pakkabill_results")
if ON_KAGGLE:
    earlier = sorted(Path("/kaggle/input").rglob("PakkaBill_final/reads")) if Path("/kaggle/input").is_dir() else []
    if len(earlier) > 1:
        raise RuntimeError("More than one earlier run is attached. Keep only the latest one.")
    if earlier and not SAVE.exists():
        shutil.copytree(earlier[0].parent, SAVE, copy_function=shutil.copyfile)  # inputs are read-only
        print("Continuing the earlier run from", earlier[0].parent)
elif USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE = Path("/content/drive/MyDrive/PakkaBill_final")
SAVE.mkdir(parents=True, exist_ok=True)
TEMP.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(TEMP / "pakkabill_hf")

keep = TEMP / "keep_torch.txt"
keep.write_text("torch==" + importlib.metadata.version("torch") + "\\n")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(keep), "transformers==4.57.6",
    "accelerate==1.16.0", "einops==0.8.2", "huggingface_hub==0.36.2", "datasets==5.0.1",
    "bitsandbytes==0.51.0", "pyyaml"], check=True)
print("Results folder:", SAVE)
'''
CODE = '''import base64, io, zipfile
CODE_ZIP = "@@BUNDLE@@"
CODE = TEMP / "pakkabill_code"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP))).extractall(CODE)
for folder in (str(CODE / "src"), str(CODE)):
    if folder not in sys.path:
        sys.path.insert(0, folder)
import yaml
config = yaml.safe_load((CODE / "config.yaml").read_text(encoding="utf-8"))
from pakkabill.model import detect_runtime, load_hf_token, load_patram
RUNTIME = detect_runtime()
load_hf_token(RUNTIME)
print("Code ready on", RUNTIME, "| model commit:", config["model"]["revision"])
'''
DATA = '''from datasets import load_dataset
from scripts.cloud_session import prepare_final
splits = json.loads((CODE / "data/splits.json").read_text(encoding="utf-8"))
DATASET, DATASET_REVISION = "jsdnrs/ICDAR2019-SROIE", "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
train = load_dataset(DATASET, split="train", revision=DATASET_REVISION).select_columns(["image", "entities"])
test = load_dataset(DATASET, split="test", revision=DATASET_REVISION).select_columns(["image", "entities"])
DATA_DIR = TEMP / "pakkabill_data"
handwritten = sorted(Path("/kaggle/input").rglob("handwritten.jsonl")) if ON_KAGGLE and Path("/kaggle/input").is_dir() else []
prepare_final(splits, lambda i: train[i], lambda i: test[i], DATA_DIR, handwritten)
'''
MODEL = '''model = globals().get("model") or load_patram(config)   # about 16 GB download the first time
print("Loaded:", model.model_id, model.quantisation, model.metadata)
'''
READ = '''from scripts.cloud_session import read_final
read_final(model, DATA_DIR, SAVE, CODE / "prompts", config)
print("ALL READINGS SAVED in", SAVE)
'''
PACK = '''bundle = TEMP / "pakkabill_final"
shutil.rmtree(bundle, ignore_errors=True)
bundle.mkdir()
shutil.copytree(SAVE / "reads", bundle / "reads")
shutil.copytree(DATA_DIR, bundle / "data")
if ON_KAGGLE:
    archive = shutil.make_archive("/kaggle/working/pakkabill_final", "zip", bundle)
    print("Done. Download pakkabill_final.zip from the Output tab and send it back in the chat.")
else:
    archive = shutil.make_archive("/content/pakkabill_final_download", "zip", bundle)
    from google.colab import files
    files.download(archive)
    print("Downloaded. Send the zip back in the chat.")
'''

def notebook():
    def cell(kind, name, text):
        base = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': text.splitlines(keepends=True)}
        return base if kind == 'markdown' else {**base, 'execution_count': None, 'outputs': []}
    parts = [('markdown', 'intro', INTRO), ('code', 'setup', SETUP), ('code', 'code', CODE.replace('@@BUNDLE@@', bundle())),
             ('code', 'data', DATA), ('code', 'model', MODEL), ('code', 'read', READ), ('code', 'pack', PACK)]
    return {'cells': [cell(*p) for p in parts],
            'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
                         'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}

if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(OUTPUT, OUTPUT.stat().st_size, 'bytes')
