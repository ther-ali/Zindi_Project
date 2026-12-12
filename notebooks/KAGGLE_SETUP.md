# Running the agent on a free Kaggle GPU

Each Kaggle account gets **about 30 GPU hours a week** for free, and a session lasts at most **12 hours**.
GPU hours count while a session is open, even if nothing runs, so **stop the session when you're done**
(the session menu at the bottom of the editor, or the ⋮ next to it under "Active Events").
With 4 teammates, we split the 600 Test questions into 4 shards of 150, one per person, and merge them at the end.

## 0. One-time account setup (each teammate)
1. Sign up at kaggle.com.
2. **Verify your phone number** (Settings → Phone verification). Without it, the GPU and Internet switches stay greyed out.

## 1. Build the notebook (on the laptop, repo root)
```powershell
.venv\Scripts\python.exe notebooks\make_kaggle_bundle.py
```
That writes `outputs\kaggle_upload\zindi_kaggle_run.ipynb`. **Cell 2 of the notebook contains the agent code** (its very
long first line), so no code dataset is needed; an attached `zindi-qa-code` dataset is ignored. It prints a code version (e.g. `d5c96b8f`), and the notebook prints the same version when it runs.
**Rebuild and re-import after every code change**, and make sure every teammate runs the same version.

## 2. The data dataset (once; it already exists as `zindi-cities-data`)
A **private** Kaggle dataset with `data\Train.csv`, `Test.csv`, `SourceManifest.csv`, `SampleSubmission.md` and
`SourceMaterials.zip` (437 MB). Kaggle unpacks the zip on upload; that's fine. Each source keeps its own licence, so keep
it private and share it only with the 3 teammates (dataset → **Settings → Sharing**).

## 3. Import and set up the notebook
1. Kaggle → **Create → New Notebook**, then **File → Import Notebook** and upload `zindi_kaggle_run.ipynb`.
2. In the right panel (**Session options**): **Accelerator = GPU T4 x2** (or P100) and **Internet = On**.
3. **Add Input** → your private `zindi-cities-data` dataset.

## 4. Train check (one person, about 15 min)
Run cells 1 to 3 in order:
- Cell 1 installs packages (including rasterio, laspy and ifcopenshell for the .tif, .laz and .ifc sources).
- Cell 2 prints `zindi_qa code <version> unpacked ...`, `source files: 200` and `GPU: Tesla T4`. There are 188 sources,
  but Kaggle also unpacks the two small `seremban_*.zip` sources into 14 files.
- Cell 3 answers the 9 Train questions. **No line should say `OutOfMemoryError`.** A line like
  `[llm] GPU out of memory ... retrying shorter` means the safety net worked, not a failure.

Then run cell 6 and download `outputs.zip` from the Output panel (it holds only traces, usage and scores).
Cell 4 (thinking mode) is optional: about 70 min on Train and too slow for Test (7–8 min per question),
so **the Test run uses fast mode.**

## 4b. Optional smoke test on Test (one person, about 1.7 hours on a T4)
Cell 4b answers only the first question of each of the 155 Test cases. Test has no answers, so it gives no score.
It shows, per file type (spreadsheets, GeoJSON, LiDAR, rasters, IFC, SQLite, ZIP), where the agent crashes, writes
failing code or cannot read a file. Set `RUN_SMOKE = True`, run cells 1–2 and 4b, then cell 6, and send `outputs.zip`.
It writes traces only (no `submission.md`), so nothing from it can be uploaded to Zindi by mistake.

## 5. Test run (each teammate runs their own shard, or one person runs all of it)
- In cell 5, set `SHARD = "1/4"`, `"2/4"`, `"3/4"` or `"4/4"` and `RUN_TEST = True`. Smoke run 2 took about 38 s
  per question on a T4 (155 questions in 1.7 hours), so a quarter (150 questions) takes about 1.6 hours.
- **One person, whole Test:** set `SHARD = "1/1"`, `RUN_TEST = True` and `RUN_SMOKE = False`, then use
  **Save Version → Save & Run All (Commit)**. 600 questions take about 6–7 hours, inside the 12-hour limit.
  Merge with just that one folder: `--from-dirs "outputs\test_shard1"`.
- **Only a TPU available (e.g. TPU v5e-8, GPU hours used up):** the code doesn't use the TPU itself; the model runs
  on that machine's CPU. Run cells 1, 2 and **2b (speed check, about 10 minutes)** first. It prints the hours for
  600 questions and a VERDICT with the shards to use. For the run, set `CPU_DTYPE` to the type it names,
  `SPEED_CHECK = False` and `RUN_TRAIN = False`, then commit one session per shard.
- Everyone must use **the same notebook build (code version), model and seed**. `merge` prints them, so a mismatch is easy to spot.
- To keep it running with the browser closed, use **Save Version → Save & Run All (Commit)**. It runs every cell in
  the background (up to 12 hours), and `outputs.zip` appears under that version's **Output** tab.
- If an interactive session dies, re-running cell 5 in the same session resumes from `traces.jsonl`. A new session
  starts empty.

## 6. Merge and submit (one person)
1. Unzip the 4 `outputs.zip` files so the `test_shardN` folders sit under `outputs\` on the laptop.
2. Merge them:
```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m zindi_qa.cli merge --run-name final --from-dirs "outputs\test_shard1,outputs\test_shard2,outputs\test_shard3,outputs\test_shard4"
```
3. Check that it prints `format check vs SampleSubmission.md: OK` and `max calls/q <= 15`, `max tokens/q <= 12000`.
4. **Uploading `outputs\final\submission.md` to Zindi needs the team's OK.** We get 1 submission a day and 20 in total.
5. Keep every `usage.jsonl` and `traces.jsonl`. The top 100 get a code review, and these logs show we stayed within the limits.
