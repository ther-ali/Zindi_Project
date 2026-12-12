# data/

Download from https://zindi.world/competitions/GenAI-for-Good-Challenge/data (sign in + join first) and place here:

```
data/
  Train.csv
  Test.csv
  SampleSubmission.md
  SourceManifest.csv
  AllowedDatasets.csv
  StarterNotebook.ipynb
  SourceMaterials.zip (~1.2 GB, 188 files)
  sources/            <- created by: .venv\Scripts\python.exe -m zindi_qa.cli extract
```
The big `SRC_535ab8cab643__3dbag_page_a.json` (437 MB) goes in `sources/` too. Its manifest path is `sources/SRC_535ab8cab643__3dbag_page_a.json`.

Data is NOT committed to git (licences vary per source; see SourceManifest.csv).
Test sources are inference-only: never train/fine-tune on them.
