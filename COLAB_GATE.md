# Run the model gate on Colab

The user explicitly chose Colab. Local PC model downloads remain prohibited.

1. Upload the UPDATED notebooks/01_model_gate.ipynb through File → Upload notebook.
   An older copy already open in Colab will not receive local file changes automatically.
2. Select Runtime → Change runtime type → GPU, then connect. Use a hosted runtime.
   The notebook prints the actual GPU and memory; availability is not guaranteed.
3. In the left Secrets panel (key icon), create HF_TOKEN and enable Notebook access.
   Use the read token belonging to the Hugging Face account approved for Patram.
   The notebook reads it with google.colab.userdata and never prints or writes it.
4. Leave the Colab default OPTION = "C" (original Patram, 4-bit) for a single-GPU trial.
   This is the Colab fallback already listed in spec 06. Compatibility is unmeasured.
   A remains available for an explicit full-float16 attempt on suitable GPU hardware.
   B remains available after its required remote-code review. Restart the runtime
   before changing loading options; do not reuse a CUDA-initialized kernel.
5. Run all cells. Expect versions/GPU information, one official electricity-bill
   example, five train receipts with labels/raw output/time/memory and a score probe.
6. Inspect the displayed answers. Fill OFFICIAL_EXAMPLE_LOOKS_CORRECT and the five
   CLEAR_AND_TOTAL_CORRECT values in the final manual inspection cell, then rerun
   that cell alone. No successful inspection is assumed automatically.
7. Download /content/pakkabill_gate/gate_report.json from Colab's Files panel.
   Alternatively, set DOWNLOAD_REPORT = True in the final download cell and run it.
   Send the report back, including if any earlier stage fails.

No source repo or asset upload is needed for this standalone gate. Model and example
assets download only inside the hosted runtime. Exact revisions are resolved and
saved. Reports embed train images and must stay out of Git.

The notebook constrains the existing Colab torch against replacement, pins
transformers==4.57.6, and records all installed versions. If it requests a restart
after changing Transformers, restart and run again. No GPU outcome is measured yet.

Cloud VM files can disappear when a session ends; save the report first. No Google
Drive access, external publication or model execution on the PC is performed.

Official references:

- https://research.google.com/colaboratory/faq.html
- https://github.com/googlecolab/colabtools/blob/main/google/colab/userdata.py
- https://github.com/googlecolab/colabtools/blob/main/google/colab/files.py

## If a single T4 was rejected as option A

The earlier detector could mistake Colab for Kaggle when /kaggle also existed.
The corrected notebook checks hosted Colab markers first. Re-upload the updated
01_model_gate.ipynb and restart the session before running from the first cell.
The first cell must print: Gate build: colab-priority-v2 | runtime: colab | option: C.
The report path must be /content/pakkabill_gate/gate_report.json.
Preserve any earlier failed report before restarting if you need its diagnostics.
Do not remove the two-GPU check; it still applies to Kaggle option A.
This preflight failure occurred before model loading; it is not a Patram quality result.
