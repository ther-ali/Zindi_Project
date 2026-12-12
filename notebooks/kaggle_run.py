# Source of the Kaggle notebook. notebooks/make_kaggle_bundle.py turns it into
# outputs/kaggle_upload/zindi_kaggle_run.ipynb: "# %%" starts a code cell, "# %% [markdown]" a markdown cell,
# and the line "# <LOADER>" becomes the one-line loader that unpacks the current src/zindi_qa code.

# %% [markdown]
# # Zindi GenAI Cities: Kaggle GPU run
#
# **Before running:** in the right panel, set **Accelerator = GPU T4 x2** (or P100) and **Internet = On**,
# and add the private **competition data** dataset as input (Train/Test/SourceManifest/SampleSubmission + SourceMaterials).
# The agent code is inside cell 2 (the very long line), so no code dataset is needed. A `zindi-qa-code` input,
# if attached, is ignored: it holds older code.
#
# **Run cells 1 to 4 in order** (or *Run All*: the Test run in cell 6 only starts if you set `RUN_TEST = True`).
#
# **No GPU left, only a TPU (e.g. TPU v5e-8)?** The model then runs on that machine's CPU. Run cells 1, 2 and 2b
# (speed check, about 10 minutes) and send the lines it prints before starting a long run.

# %%
# 1. Packages (needs Internet = On)
import importlib.util, subprocess, sys
if importlib.util.find_spec("torch") is None:  # some TPU images have no PyTorch; its small CPU build is all we need
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "torch", "--index-url",
                    "https://download.pytorch.org/whl/cpu"], check=True)
!pip -q install rank-bm25 odfpy pyogrio "transformers>=4.56" accelerate geopandas python-docx pypdf rasterio "laspy[lazrs]" ifcopenshell

# %%
# 2. Agent code + data + GPU check. The first (very long) line unpacks the agent code into /kaggle/working/code/src.
#    Must print the code version, "source files: 200" and "GPU: Tesla T4" (or P100). On a TPU machine it prints
#    "GPU: NONE, so the model runs on the CPU" with the CPU details: then run cell 2b.
# <LOADER>
import importlib, os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch touches the GPU
if "/kaggle/working/code/src" not in sys.path:
    sys.path.insert(0, "/kaggle/working/code/src")
for _m in [m for m in sys.modules if m == "zindi_qa" or m.startswith("zindi_qa.")]:
    del sys.modules[_m]  # a running kernel keeps old imported code; drop it so the code unpacked above is used
importlib.invalidate_caches()
from zindi_qa.kaggle_setup import setup, speed_check
DATA, OUT, BASE = setup()
from zindi_qa.cli import main

# %%
# 2b. Only on a machine WITHOUT a GPU (e.g. TPU v5e-8, where the model runs on the CPU); on a GPU it does nothing.
#     The speed check takes about 10 minutes. It times float32 and bfloat16 and prints the hours for all 600 Test
#     questions and a VERDICT. Send those lines in the chat. For a Test run after the check, set CPU_DTYPE to the
#     type it names and SPEED_CHECK = False, so the run does not repeat the check.
import torch
SPEED_CHECK = True
CPU_DTYPE = "float32"
if not torch.cuda.is_available():
    if SPEED_CHECK:
        CPU_DTYPE = speed_check()
    BASE = [*BASE, "--dtype", CPU_DTYPE]
    print("model weights on the CPU:", CPU_DTYPE)

# %%
# 3. Train check, fast mode: 9 questions, about 10-15 min on a T4 (longer on a CPU; set RUN_TRAIN = False to skip).
#    There must be NO "OutOfMemoryError" lines. "[llm] GPU out of memory ... retrying shorter" is the
#    safety net working, not a crash. The score at the end is the local proxy score (0 to 1).
RUN_TRAIN = True
if RUN_TRAIN:
    main(["eval", *BASE, "--run-name", "train_fast"])

# %%
# 4. OPTIONAL: thinking mode on Train, about 7-8 min per question (about 70 min). Only to compare with cell 3;
#    too slow for the 600 Test questions. Remove the "#" to run it.
# main(["eval", *BASE, "--thinking", "--run-name", "train_think"])

# %%
# 4b. OPTIONAL smoke test on Test: the first question of every case (155 questions, about 1.7 h on a T4).
#     No score (Test has no answers); it shows crashes, code errors and unreadable files per file type.
#     Set RUN_SMOKE = True to run it, then run cell 6 and send outputs.zip.
RUN_SMOKE = False
if RUN_SMOKE:
    main(["submit", *BASE, "--one-per-case", "--shard", "1/1", "--run-name", "test_smoke"])

# %%
# 5. Test run, fast mode. A T4 takes about 38 s per question: all 600 ("1/1") about 6-7 h, a quarter ("1/4" ...
#    "4/4", one per teammate) about 1.6 h. Set SHARD and RUN_TEST = True; for a long run use Save & Run All (Commit).
#    Re-running with the same run-name resumes within the same session. Download the outputs before it ends.
SHARD = "1/4"
RUN_TEST = False
if RUN_TEST:
    main(["submit", *BASE, "--shard", SHARD, "--run-name", f"test_shard{SHARD[0]}"])
else:
    print("Test run skipped: set RUN_TEST = True to answer shard", SHARD)

# %%
# 6. Pack the results (traces, usage, scores, answers; not the per-question work folders, which hold copies of
#    the source files), then download outputs.zip from the right panel (Output -> /kaggle/working).
import zipfile
from pathlib import Path
with zipfile.ZipFile("/kaggle/working/outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in Path(OUT).rglob("*"):
        if p.is_file() and "work" not in p.relative_to(OUT).parts:
            z.write(p, p.relative_to(OUT).as_posix())
print("outputs.zip:", [n for n in zipfile.ZipFile("/kaggle/working/outputs.zip").namelist()])

# %% [markdown]
# ### After the Test shards
# One person puts the 4 `test_shardN` folders under `outputs\` on the laptop and merges them with
# `python -m zindi_qa.cli merge --run-name final --from-dirs outputs\test_shard1,...` (see notebooks/KAGGLE_SETUP.md).
# **Do not upload to Zindi without the team's OK:** 1 submission a day, 20 in total.
