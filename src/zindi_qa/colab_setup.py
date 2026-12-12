"""Google Colab setup in one call. The competition files live in a Google Drive folder (default MyDrive/zindi):

    Train.csv, Test.csv, SourceManifest.csv, SampleSubmission.md, SourceMaterials.zip

They are copied to the Colab disk (fast reads, hard links work there). The run folders (traces, answers, scores)
are written to MyDrive/zindi/outputs, so a disconnected session loses nothing: re-running the same cell resumes.
The per-question scratch folders stay on the Colab disk (/content/work).

    from google.colab import drive; drive.mount("/content/drive")
    from zindi_qa.colab_setup import setup; DATA, OUT, BASE = setup()

Without Drive (e.g. the Drive sign-in fails), setup(use_drive=False) asks for the 5 files with an upload button and
keeps everything on the Colab disk: results then survive only as long as the session, so download them (cell 6).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from .kaggle_setup import COMPETITION_FILES, report_gpu

DRIVE_DIR = "/content/drive/MyDrive/zindi"
NEEDED = COMPETITION_FILES + ["SourceMaterials.zip"]


def _big_zip(folder: Path) -> Path | None:
    """SourceMaterials.zip, or the same archive under another name (on Zindi: SRC_535ab8cab643__3dbag_page_a.json)."""
    import zipfile

    if (folder / "SourceMaterials.zip").is_file():
        return folder / "SourceMaterials.zip"
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.stat().st_size > 100e6 and zipfile.is_zipfile(p):
            return p
    return None


def _find_data_dir(drive_dir: Path) -> Path:
    """The Drive folder holding SourceManifest.csv: drive_dir itself, else a search of My Drive up to 4 levels deep
    (the folder may be called 'Zindi', 'Zindi Project/data', ...). Raises with the top of My Drive listed."""
    if (drive_dir / "SourceManifest.csv").is_file():
        return drive_dir
    root = drive_dir if drive_dir.is_dir() and drive_dir.name != "zindi" else drive_dir.parent
    if not root.is_dir():
        raise FileNotFoundError(f"{root} does not exist: Google Drive is not mounted (cell 2 mounts it).")
    for depth in range(1, 5):
        hits = sorted(root.glob("/".join(["*"] * (depth - 1) + ["SourceManifest.csv"])))
        hits = [h for h in hits if ".Trash" not in h.parts]
        if hits:
            if len(hits) > 1:
                print("several folders hold SourceManifest.csv; using the first:", [str(h.parent) for h in hits])
            print("competition files found in", hits[0].parent)
            return hits[0].parent
    top = sorted(p.name + ("/" if p.is_dir() else "") for p in root.iterdir())[:40]
    raise FileNotFoundError(f"no SourceManifest.csv anywhere in {root} (4 levels deep). Upload the 5 competition files "
                            f"into a folder called 'zindi' in My Drive, or set USE_DRIVE = False. My Drive holds: {top}")


def _upload(folder: Path, needed: list[str]) -> Path:
    """Ask for the competition files with Colab's upload button (once per session) and keep them in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = [f for f in needed if not (folder / f).is_file()]
    while missing:
        print(f"Click 'Choose Files' and select these {len(missing)} files from your computer (all at once; "
              f"SourceMaterials.zip is 459 MB, so the upload takes a few minutes): {missing}", flush=True)
        from google.colab import files

        for name, blob in files.upload().items():
            base = Path(name).name
            for want in needed:  # a re-upload in the same session may be saved as 'Test (1).csv'
                if base == want or (base.startswith(Path(want).stem + " (") and base.endswith(Path(want).suffix)) or \
                        (want == "SourceMaterials.zip" and len(blob) > 100e6 and blob[:2] == b"PK"):  # the Zindi name
                    (folder / want).write_bytes(blob)
            extra = Path.cwd() / name  # Colab also saves a copy in the current folder: drop it to save disk
            if extra.is_file() and extra.resolve().parent != folder.resolve():
                extra.unlink()
        missing = [f for f in needed if not (folder / f).is_file()]
        if missing:
            print("still missing:", missing)
    return folder


def setup(drive_dir: str = DRIVE_DIR, model: str = "Qwen/Qwen3-1.7B", seed: int = 42, local: str = "/content",
          use_drive: bool = True):
    """Copy the data from Drive (or from an upload, use_drive=False) to the Colab disk and return (DATA, OUT, BASE)
    like kaggle_setup.setup()."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch touches the GPU
    os.environ.setdefault("HF_HOME", str(Path(local) / "hf"))
    os.environ.setdefault("USE_TORCH_XLA", "0")  # TPU runtimes: keep transformers off torch_xla; the model runs on the CPU
    from .data_io import extract_sources

    data = Path(local) / "data"
    need = NEEDED if use_drive or not (data / "sources").exists() else COMPETITION_FILES  # zip already unpacked here
    drive = _find_data_dir(Path(drive_dir)) if use_drive else _upload(Path(local) / "upload", need)
    archive = _big_zip(drive) if "SourceMaterials.zip" in need else None
    missing = [f for f in need if f != "SourceMaterials.zip" and not (drive / f).is_file()]
    missing += ["SourceMaterials.zip"] if "SourceMaterials.zip" in need and archive is None else []
    if missing:
        have = sorted(p.name for p in drive.iterdir())[:40]
        raise FileNotFoundError(f"missing in {drive}: {missing}. The folder holds: {have}. "
                                "Upload them there (see notebooks/COLAB_SETUP.md).")
    data.mkdir(parents=True, exist_ok=True)
    for f in COMPETITION_FILES:
        shutil.copy(drive / f, data / f)
    if not (data / "sources").exists():
        print("copying SourceMaterials.zip and extracting it (1-3 min)...", flush=True)
        if use_drive:
            shutil.copy(archive, data / "SourceMaterials.zip")
        else:  # the upload is already on the Colab disk: move it instead of keeping two 459 MB copies
            shutil.move(str(archive), data / "SourceMaterials.zip")
        print("extracted", extract_sources(data))
        (data / "SourceMaterials.zip").unlink()
    n = sum(1 for p in (data / "sources").rglob("*") if p.is_file())
    print(f"source files: {n} (188 expected)")
    report_gpu()
    out, work = (drive / "outputs" if use_drive else Path(local) / "outputs"), Path(local) / "work"
    out.mkdir(parents=True, exist_ok=True)
    print("results go to", out, "" if use_drive else "(Colab disk: lost when the session ends, so run cell 6 to download)")
    base = ["--data", str(data), "--out", str(out), "--work-dir", str(work), "--llm", "hf", "--model", model,
            "--seed", str(seed)]
    return data, out, base
