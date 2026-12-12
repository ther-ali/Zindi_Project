"""Build the Kaggle files from the current code:

  outputs/kaggle_upload/zindi_kaggle_run.ipynb   the notebook to import on Kaggle (File -> Import Notebook);
                                                 cell 1 carries the agent code, so no code dataset is needed
  outputs/kaggle_upload/loader_cell.py           that cell 1 on its own (one line), to refresh an existing notebook
  outputs/kaggle_upload/zindi-qa-code.zip        the same code as a zip, if you prefer a Kaggle code dataset
  outputs/colab_upload/zindi_colab_run.ipynb     the Google Colab notebook (File -> Upload notebook), cells from
                                                 notebooks/colab_run.py, data and results on Google Drive

    .venv\\Scripts\\python.exe notebooks\\make_kaggle_bundle.py

Rebuild and re-import after every code change. The notebook cells come from notebooks/kaggle_run.py.
(Python zipfile writes '/' paths; Windows PowerShell 5.1 Compress-Archive writes '\\', which breaks on Linux.)
"""
import base64
import hashlib
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out_dir = root / "outputs" / "kaggle_upload"
out_dir.mkdir(parents=True, exist_ok=True)
code = sorted((root / "src" / "zindi_qa").glob("*.py"))
extra = [root / f for f in ("requirements.txt", "pyproject.toml", "notebooks/kaggle_run.py", "notebooks/KAGGLE_SETUP.md",
                            "notebooks/colab_run.py", "notebooks/COLAB_SETUP.md")]

# 1. zip (code dataset route)
zip_path = out_dir / "zindi-qa-code.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in code + extra:
        if f.exists():
            z.write(f, f.relative_to(root).as_posix())

# 2. one-line loader: code only, maximum compression, base64 (one line, so editors cannot re-indent it)
small = out_dir / "code_only.zip"
with zipfile.ZipFile(small, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in code:
        z.write(f, f.relative_to(root).as_posix())
blob = small.read_bytes()
small.unlink()
version = hashlib.sha256(blob).hexdigest()[:8]


def make_loader(target: str) -> str:
    """One line that unpacks the code into target/src and sets ZQA_VERSION (run folders are named with it)."""
    return (f'import base64, io, zipfile; zipfile.ZipFile(io.BytesIO(base64.b64decode("{base64.b64encode(blob).decode()}")))'
            f'.extractall("{target}"); ZQA_VERSION = "{version}"; print("zindi_qa code {version} unpacked to {target}/src")')


loader = make_loader("/kaggle/working/code")
(out_dir / "loader_cell.py").write_text(loader, encoding="utf-8")


# 3. notebook from the "# %%" cells of kaggle_run.py
def cells_from(source: str, loader: str) -> list[dict]:
    cells, kind, lines = [], None, []

    def flush():
        while lines and not lines[-1].strip():
            lines.pop()
        if kind is None:
            return
        if kind == "markdown":
            text = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": _join(text)})
        else:
            text = [loader if ln.strip() == "# <LOADER>" else ln for ln in lines]
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": _join(text)})

    for ln in source.splitlines():
        if ln.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in ln else "code"), []
        elif kind is not None:
            lines.append(ln)
    flush()
    return cells


def _join(lines: list[str]) -> list[str]:
    return [ln + "\n" for ln in lines[:-1]] + lines[-1:]


def write_notebook(cells_src: str, loader: str, path: Path, extra_meta: dict | None = None) -> dict:
    nb = {"cells": cells_from((root / "notebooks" / cells_src).read_text(encoding="utf-8"), loader),
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}, "zindi_qa_code_version": version, **(extra_meta or {})},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return nb


nb_path = out_dir / "zindi_kaggle_run.ipynb"
nb = write_notebook("kaggle_run.py", loader, nb_path)
colab_path = root / "outputs" / "colab_upload" / "zindi_colab_run.ipynb"
write_notebook("colab_run.py", make_loader("/content/code"), colab_path,  # opens with a T4 GPU runtime selected
               {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}})

print(f"code version {version}")
print(f"built {nb_path} ({nb_path.stat().st_size // 1024} KB, {len(nb['cells'])} cells)")
print(f"built {out_dir / 'loader_cell.py'} and {zip_path.name}")
print(f"built {colab_path} ({colab_path.stat().st_size // 1024} KB)")
