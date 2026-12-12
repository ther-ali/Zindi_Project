# Running the agent on Google Colab

Colab gives the same free **T4 GPU** as Kaggle, and the agent code is identical (same code version in both notebooks).
The differences:
- the competition data comes from your **Google Drive**;
- results are written back to Drive after every question, so a disconnect loses nothing (re-run the cell and it resumes).

If the Drive sign-in won't work, the notebook also runs **without Drive** (section 3b).

## 1. Put the data on Google Drive (once per person)
1. In Google Drive, create a folder **zindi** directly under *My Drive*.
2. Upload these 5 files from the project's `data\` folder into it:
   - `Train.csv`
   - `Test.csv`
   - `SourceManifest.csv`
   - `SampleSubmission.md`
   - `SourceMaterials.zip` (459 MB). On Zindi this file is called `SRC_535ab8cab643__3dbag_page_a.json`; it must be named `SourceMaterials.zip`.
3. Keep the folder **private**. It is competition data: don't share it outside the team.

Another folder name or place works too (e.g. *My Drive › Zindi Project › data*): cell 2 searches My Drive for
`SourceManifest.csv`, up to 4 folders deep, and prints where it found it. The zip may also keep its Zindi name.
Results then go to an `outputs` folder next to the data.

## 2. Open the notebook
1. Build it on the laptop (after every code change), in the project folder:
   `.venv\Scripts\python.exe notebooks\make_kaggle_bundle.py` in PowerShell, or
   `.venv/Scripts/python.exe notebooks/make_kaggle_bundle.py` in Git Bash (it needs forward slashes). It prints the code version and writes
   `outputs\colab_upload\zindi_colab_run.ipynb` (and the Kaggle notebook).
2. Go to colab.research.google.com, then *File → Upload notebook*, and pick that `.ipynb`.
3. Check *Runtime → Change runtime type* says **T4 GPU** (the notebook asks for it, but Colab may give a CPU if
   the free GPU quota is used up).

## 3. Run it
| Cell | What it does | Time |
|---|---|---|
| 1 | Installs packages | about 1 min |
| 2 | Asks for access to your Drive (allow it), unpacks the code, copies and extracts the data. Must print the code version, `source files: 188 (188 expected)` and `GPU: Tesla T4` | 2–4 min |
| 2b | Only without a GPU (TPU or CPU runtime): speed check; prints the hours for 600 questions and a VERDICT. Does nothing on a GPU | about 10 min |
| 3 | Train check (9 questions) with a local proxy score (`RUN_TRAIN = False` skips it) | about 10 min |
| 4 | Smoke test on Test (set `RUN_SMOKE = True`): one question per case, 155 questions, no score | about 1.7 h |
| 5 | Test run (set `SHARD` and `RUN_TEST = True`): a quarter (`"1/4"` … `"4/4"`, 150 questions) or all of it (`"1/1"`) | about 1.6 h per quarter, 6–7 h for all |
| 6 | Zips this version's results to `outputs_<version>.zip` (on Drive: *My Drive › zindi*) and downloads it | seconds |

Cell 6 only packs folders of the current code version. Send that zip.
Free Colab rarely keeps a GPU for 6–7 hours, so run **quarters**: one per session (with Drive, each resumes where it
stopped), or one per teammate on their own Colab accounts.

## 3b. Without Google Drive
In cell 2, set `USE_DRIVE = False` and run it. A **Choose Files** button appears under the cell: select the 5 files
from the project's `data\` folder all at once (the 459 MB zip takes a few minutes to upload). Then:
- results are written to the Colab disk (`/content/outputs`), **not** Drive: a disconnect or a closed session loses them;
- so run one quarter per session (`SHARD = "1/4"` …) and **run cell 6 right after it** to download `outputs_<version>.zip`;
- re-running cell 2 in the same session doesn't ask for the files again; a new session does.

## 4. Disconnects and limits
- Free Colab disconnects after a while without interaction, or when the day's GPU time runs out. Keep the tab open.
- After a disconnect: reconnect, run cells 1 and 2, then the same run cell. It prints
  `resuming …: N done, M to go` and continues. A broken last line from the disconnect is dropped and that
  question re-runs.
- Every run folder is named with the code version (e.g. `test_smoke_d5c96b8f`). New code always starts a new folder,
  so it never resumes, or mixes with, a run of older code.
- "Cannot connect to GPU backend" means the free GPU quota is used up for now: try later or use a teammate's account.
  If only a TPU or CPU runtime is offered, run cells 1, 2 and 2b: the speed check says whether that is usable.
- `MessageError: credential propagation was unsuccessful` in cell 2 means Drive access was not fully granted.
  Run cell 2 again and, in the Google sign-in window:
  - pick the **same account** that is signed in to Colab (top right) and that holds the `zindi` folder;
  - tick **Select all** (or every box) on the permissions page; unticked Drive access causes exactly this error;
  - allow pop-ups for colab.research.google.com.

  If it still fails, do *File → Save a copy in Drive*, open that copy, click the folder icon on the left, then
  **Mount Drive** (no pop-up for notebooks saved in your Drive), and run cell 2 again. Still failing (some work
  accounts block it): use section 3b, without Drive.

## 5. After the Test shards
Each teammate downloads their `outputs_<version>.zip` (cell 6) and sends it. On the laptop, unzip them under
`outputs\` and merge the shard folders (one folder if a single `"1/1"` run did everything):

`python -m zindi_qa.cli merge --run-name final --from-dirs outputs\test_shard1_<version>,outputs\test_shard2_<version>,outputs\test_shard3_<version>,outputs\test_shard4_<version>`

All four shards should use the same code version. **Do not upload to Zindi without the team's OK:** 1 submission a day, 20 in total.
