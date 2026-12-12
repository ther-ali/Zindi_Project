# GenAI for Good: Cities Edition (Team repo)

Track: **Rivne, Ukraine: Energy Advisory AI Assistant**. The deadline for both Phase 1 parts is **13 Dec 2026, 23:59 EST**.
See [PLAN.md](PLAN.md) for the rules, the timeline and who does what.

## Final technical-assessment run (12 Dec 2026)
- Code version **d5c96b8f** (SHA-256 of the `src/zindi_qa/*.py` bundle, printed by the notebooks), model **Qwen/Qwen3-1.7B** in fast (non-thinking) mode, fixed seed.
- All 600 Test questions, run as 4 quarters (`--shard k/4`) on a Google Colab T4, about 5.7 GPU hours in total.
- Merged file: `outputs/final_d5c96b8f/submission.md`. Format check against `SampleSubmission.md` passed.
- Budget: at most 5 model calls and 3,953 generated tokens on any question (limits: 15 and 12,000). Proof: `usage.jsonl` in each quarter's run folder.
- The code ran cleanly on 383 of 600 questions (64%): transport 90/148, buildings and energy 147/261, urban greenery 146/191.

To reproduce: build the notebook with `python notebooks/make_kaggle_bundle.py`, then follow [notebooks/COLAB_SETUP.md](notebooks/COLAB_SETUP.md) with `SHARD = "1/4"` … `"4/4"`, and merge with `cli merge`.

## Layout
```
src/zindi_qa/
  data_io.py     load Train/Test/SourceManifest (column names auto-resolved)
  parsers.py     PDF / XLSX / CSV / DOCX / (Geo)JSON -> citable chunks (+ raw tables/features for tools)
  retrieval.py   BM25 + optional dense embeddings (reciprocal-rank fusion)
  llm.py         <=3B model backends (HF transformers / local OpenAI-compatible server) + BudgetGuard (15 calls, 12k tokens/question)
  pipeline.py    baseline RAG: retrieve in referenced sources -> 1 call -> JSON {answer, evidence}
  submission.py  Markdown submission writer (ALIGN WITH SampleSubmission.md!)
  evaluate.py    local proxy of the judge score on Train.csv (for A/B only)
  cli.py         inspect / eval / submit
narrative/       narrative proposal drafts (IEEE funding portal)
data/            competition data (not in git)
```

## Setup
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest
```

## Run
```powershell
.venv\Scripts\python.exe -m zindi_qa.cli extract                       # SourceMaterials.zip -> data\sources (hash-checked names)
.venv\Scripts\python.exe -m zindi_qa.cli eval --llm hf                 # agent, Qwen/Qwen3-1.7B, all 9 Train questions
.venv\Scripts\python.exe -m zindi_qa.cli eval --llm hf --thinking --ids 0b7af6de   # thinking mode, one question
.venv\Scripts\python.exe -m zindi_qa.cli submit --llm hf               # full Test -> outputs\sub_*\submission.md (fast mode: thinking is ~7 min/question on a T4)
.venv\Scripts\python.exe -m zindi_qa.cli submit --llm hf --shard 2/4 --run-name test_shard2   # one teammate's quarter; re-run resumes
.venv\Scripts\python.exe -m zindi_qa.cli merge --run-name final --from-dirs outputs\test_shard1,outputs\test_shard2,...  # -> outputs\final\submission.md
```
**GPU runs:** Google Colab, see [notebooks/COLAB_SETUP.md](notebooks/COLAB_SETUP.md) (results saved on Drive, resumes after disconnects), or Kaggle, see [notebooks/KAGGLE_SETUP.md](notebooks/KAGGLE_SETUP.md).
Each run folder has `traces.jsonl`, which records, per question, the source cards, every code attempt with its output or error, and the final answer. Read it before changing prompts.

How the agent works (`agent.py`):
1. **select**: the model picks the relevant tables from a catalogue of sheet titles, plus keyword matches.
2. **code**: the model writes Python against `tools.py` (`lookup`, `cell`, `find`, `table`, `geo`, `text`, `num`). We run it, and it gets up to 2 fixes.
3. **answer**: the model writes the sentence answer and the `SRC | location | claim` evidence from the printed output.

That's 3–5 calls and well under 12k tokens per question.
This laptop has no GPU. For real model runs, use a Kaggle or Colab GPU notebook (both free), or run a local
`llama-server` with a 3B GGUF and use `--llm openai`. Every run writes `usage.jsonl`, which proves we
stayed within the call and token limits.

## Compliance checklist (code review for the top 100)
- [x] One generative model, ≤ 3B params: Qwen/Qwen3-1.7B (Apache 2.0). Its name, mode and seed are recorded for every question in `traces.jsonl`.
- [x] ≤ 15 calls and ≤ 12k generated tokens per question (`usage.jsonl`; max 5 calls, 3,953 tokens).
- [x] No training or adaptation on Test questions or sources. The model is used as released; prompt examples are filled in at inference time only.
- [x] Only open-source packages and the competition's own sources. No paid APIs.
- [x] Seeds set (`--seed`, default 42). `requirements.txt` lists the packages; the notebooks pin the Colab/Kaggle environment at run time.
- [x] Apache 2.0 licence for our code: see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## License
Copyright 2026 The zindi-qa Authors. Licensed under the [Apache License, Version 2.0](LICENSE).
Third-party packages keep their own licences (see [NOTICE](NOTICE)); the competition data in `data/` is not part of this release.
