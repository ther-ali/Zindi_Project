# Source of the Google Colab notebook. notebooks/make_kaggle_bundle.py turns it into
# outputs/colab_upload/zindi_colab_run.ipynb, the same way as the Kaggle notebook ("# <LOADER>" becomes the one-line
# loader that unpacks the current src/zindi_qa code and sets ZQA_VERSION). Guide: notebooks/COLAB_SETUP.md.

# %% [markdown]
# # Zindi GenAI Cities: Colab GPU run
#
# **Before running:** *Runtime → Change runtime type → T4 GPU*. The competition files must be in your Google Drive
# folder **My Drive › zindi**: `Train.csv`, `Test.csv`, `SourceManifest.csv`, `SampleSubmission.md`, `SourceMaterials.zip`.
# Keep that folder private (competition data).
#
# Results are written to **My Drive › zindi › outputs**, one folder per run, named with the code version.
# If Colab disconnects, reconnect and run cells 1, 2 and the same run cell again: it resumes where it stopped.
#
# **Drive sign-in fails** ("credential propagation was unsuccessful")? See COLAB_SETUP.md, or set `USE_DRIVE = False`
# in cell 2: you then upload the 5 files from your computer in cell 2, and results stay on the Colab disk until you
# download them with cell 6 (a disconnect loses them, so run one quarter of Test per session).
#
# **No GPU offered** (only TPU or CPU)? Run cells 1, 2 and 2b (speed check) and send the lines it prints.

# %%
# 1. Packages (about 1 min)
import importlib.util, subprocess, sys
if importlib.util.find_spec("torch") is None:  # some TPU runtimes have no PyTorch; its small CPU build is all we need
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "torch", "--index-url",
                    "https://download.pytorch.org/whl/cpu"], check=True)
!pip -q install rank-bm25 odfpy pyogrio "transformers>=4.56" accelerate geopandas python-docx pypdf rasterio "laspy[lazrs]" ifcopenshell

# %%
# 2. Google Drive + agent code + data + GPU check. Colab asks for access to your Drive: pick the account that has the
#    'zindi' folder and tick ALL the boxes. Must print the code version, "source files: 188 (188 expected)" and
#    "GPU: Tesla T4". USE_DRIVE = False skips Drive: an upload button then asks for the 5 files from your computer.
USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception as e:  # e.g. "credential propagation was unsuccessful"
        raise RuntimeError(f"Google Drive did not connect ({e}). Re-run this cell and, in the Google window, pick the "
                           "account that has My Drive > zindi and tick every box. Still failing: set USE_DRIVE = False "
                           "and run this cell again to upload the files instead.") from None
# <LOADER>
import importlib, os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch touches the GPU
if "/content/code/src" not in sys.path:
    sys.path.insert(0, "/content/code/src")
for _m in [m for m in sys.modules if m == "zindi_qa" or m.startswith("zindi_qa.")]:
    del sys.modules[_m]  # a running kernel keeps old imported code; drop it so the code unpacked above is used
importlib.invalidate_caches()
from zindi_qa.colab_setup import setup
from zindi_qa.kaggle_setup import speed_check
DATA, OUT, BASE = setup(use_drive=USE_DRIVE)  # data: My Drive > zindi (or any folder in My Drive), or the upload
from zindi_qa.cli import main

# %%
# 2b. Only on a runtime WITHOUT a GPU (TPU or CPU: the model then runs on the CPU); on a GPU it does nothing.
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
# 3. Train check, fast mode: 9 questions, about 10 min on a T4 (set RUN_TRAIN = False to skip it).
#    There must be NO "OutOfMemoryError" lines. The score at the end is the local proxy score (0 to 1).
RUN_TRAIN = True
if RUN_TRAIN:
    main(["eval", *BASE, "--run-name", f"train_fast_{ZQA_VERSION}"])

# %%
# 4. Smoke test on Test: the first question of every case (155 questions, about 1.7 h on a T4). No score (Test has no
#    answers); it shows code errors and unreadable files per file type. Set RUN_SMOKE = True, run it, then cell 6.
RUN_SMOKE = False
if RUN_SMOKE:
    main(["submit", *BASE, "--one-per-case", "--shard", "1/1", "--run-name", f"test_smoke_{ZQA_VERSION}"])

# %%
# 5. Test run, fast mode. A T4 takes about 38 s per question: a quarter ("1/4", "2/4", "3/4", "4/4") about 1.6 h,
#    all 600 ("1/1") about 6-7 h, which free Colab often cuts off, so run quarters (one per session or teammate).
#    Set SHARD and RUN_TEST = True. With Drive, after a disconnect run cells 1, 2 and this cell again: it resumes.
#    Without Drive, run cell 6 after each quarter, before the session ends.
SHARD = "1/4"
RUN_TEST = False
if RUN_TEST:
    main(["submit", *BASE, "--shard", SHARD, "--run-name", f"test_shard{SHARD[0]}_{ZQA_VERSION}"])
else:
    print("Test run skipped: set RUN_TEST = True to answer shard", SHARD)

# %%
# 6. Pack this code version's results (traces, usage, scores, answers; not the scratch folders) into
#    outputs_<version>.zip (on Drive: My Drive > zindi) and download it.
import zipfile
from pathlib import Path
from google.colab import files
zp = Path(OUT).parent / f"outputs_{ZQA_VERSION}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in Path(OUT).rglob("*"):
        rel = p.relative_to(OUT)
        if p.is_file() and rel.parts[0].endswith(ZQA_VERSION) and "work" not in rel.parts:
            z.write(p, rel.as_posix())
print(zp, [n for n in zipfile.ZipFile(zp).namelist()])
files.download(str(zp))

# %% [markdown]
# ### After the Test shards
# Each teammate's shard is in their own Drive under `zindi/outputs/test_shardN_<version>` (or in the downloaded
# `outputs_<version>.zip`). One person collects the 4
# folders under `outputs\` on the laptop and merges them with
# `python -m zindi_qa.cli merge --run-name final --from-dirs outputs\test_shard1_<version>,...` (see notebooks/COLAB_SETUP.md).
# **Do not upload to Zindi without the team's OK:** 1 submission a day, 20 in total.
