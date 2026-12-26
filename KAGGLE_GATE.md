# Run the standalone model gate on Kaggle

For Colab, use COLAB_GATE.md instead. The same notebook detects either host.

Only this notebook is needed:

    notebooks/01_model_gate.ipynb

1. Sign in to Kaggle and create a new notebook.
2. Use File → Import Notebook and upload 01_model_gate.ipynb from Desktop/Pratam/pakkabill/notebooks.
3. In notebook settings, enable Internet and select GPU T4 x2. Verify your Kaggle account if GPU is unavailable.
4. Open Add-ons → Secrets, add a secret named HF_TOKEN, and enable access for this notebook.
   Use a read token from the same Hugging Face account that received Patram approval.
5. Leave OPTION = "A" and REVISION = "main" for the first trial. The notebook resolves main
   to a full immutable SHA before loading, and prints/saves it. All model/source/asset
   downloads are on Kaggle. Kaggle's installed torch is constrained against replacement.
6. Run all cells. Expect GPU/version information, one official electricity-bill example,
   five SROIE train images with raw text/labels/time/memory, and a separate score probe.
7. Inspect the images and answers. In the final cell set OFFICIAL_EXAMPLE_LOOKS_CORRECT
   to True/False and fill the five CLEAR_AND_TOTAL_CORRECT values in printed ID order.
   Mark True only for a clear receipt with the correct extracted total. Rerun that cell
   alone. The specified criterion requires an acceptable official example and at least 4/5.
8. Download /kaggle/working/gate_report.json from the notebook's output files and send it back.
   It embeds the displayed images plus raw answers, reference labels, timings, GPU memory,
   versions, exact revisions and any redacted errors. Keep it out of Git.

No other asset upload is needed. The gate downloads examples/assets/electricity-bill.png
using Kaggle Secrets at the pinned official revision. The other official example
assets are unnecessary for this gate.

If A fails, download the report before changing anything. Use a fresh kernel/session
for option B, then C, in the architecture's order. Each attempt preserves any earlier
report already in the working directory. A new Kaggle session does not retain files
unless you export them.

B uses the community model and one visible T4. Before loading, the notebook saves its
pinned Python files to /kaggle/working/community_code/<revision> and stops until you
inspect them. After review set COMMUNITY_CODE_REVIEWED = True in a code cell, then rerun
from the authentication/preflight cell. Code-review permission is not a quality result.
C tries the original with the standard bitsandbytes 4-bit setting. Compatibility is
unknown; failures are saved rather than silently changing precision or device placement.

The optional token-score probe uses documented Transformers flags. Patram support
is being tested, not assumed. A failed probe is recorded separately from basic reading.
Field confidence stays null because per-field token alignment is not yet implemented.

If source verification fails, send the report and the new pinned hf_examples.py before
changing the adapter. If installation, access, loading or inference fails, send the
saved report. The complete error is preserved with tokens redacted.

Do not run the model gate on the PC. Do not run test evaluation or create freeze-v1.
Do not choose calibration rules, thresholds or final run size from test data.
After the gate we will complete the production loader from measured evidence.
