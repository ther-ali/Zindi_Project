"""Command line entry point.

  python -m zindi_qa.cli inspect                      # look at the data once downloaded
  python -m zindi_qa.cli extract                      # unzip SourceMaterials.zip into data/sources
  python -m zindi_qa.cli eval   --llm hf              # agent on Train.csv with Qwen/Qwen3-1.7B, proxy score
  python -m zindi_qa.cli eval   --llm hf --ids 06ffb5b9,0840316b   # just some questions
  python -m zindi_qa.cli submit --llm hf --model Qwen/Qwen2.5-3B-Instruct
  python -m zindi_qa.cli submit --llm openai --model qwen2.5-3b --base-url http://localhost:8080/v1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import os

# keep model weights on the project drive (C: is nearly full on the dev laptop)
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# fewer fragmentation OOMs on small GPUs (read when CUDA first allocates; the Kaggle notebook also sets it early)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .data_io import extract_sources, load_manifest, load_questions, resolve_columns  # noqa: E402
from .evaluate import score  # noqa: E402
from .llm import make_llm, write_usage_log  # noqa: E402
from .pipeline import Corpus, run  # noqa: E402
from .submission import validate_against_sample, write_submission  # noqa: E402


def _llm(args):
    if args.llm == "echo":
        return make_llm("echo")
    if args.llm == "hf":
        return make_llm("hf", model_id=args.model, seed=args.seed, thinking=args.thinking, dtype=args.dtype)
    return make_llm("openai", model=args.model, base_url=args.base_url, seed=args.seed)


def _corpus(data: Path):
    man = data / "SourceManifest.csv"
    return Corpus(load_manifest(man) if man.exists() else None, data / "sources")


def cmd_inspect(args):
    import pandas as pd

    d = Path(args.data)
    for name in ["Train.csv", "Test.csv", "SourceManifest.csv", "AllowedDatasets.csv"]:
        p = d / name
        if not p.exists():
            print(f"-- {name}: MISSING")
            continue
        df = pd.read_csv(p, dtype=str)
        print(f"-- {name}: {df.shape}\n   columns: {list(df.columns)}\n   resolved: {resolve_columns(df)}")
        print(df.head(3).to_string(max_colwidth=80), "\n")
    s = d / "SampleSubmission.md"
    if s.exists():
        print("-- SampleSubmission.md (first 1500 chars):\n" + s.read_text(encoding="utf-8")[:1500])
    src = d / "sources"
    if src.exists():
        from collections import Counter

        print("-- source file types:", Counter(p.suffix.lower() for p in src.rglob("*") if p.is_file()))


def _out_dir(args, prefix: str) -> Path:
    """--run-name gives a fixed folder, so a re-run resumes instead of starting over."""
    return Path(args.out) / (args.run_name or f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}")


def _select(args, qs):
    if args.ids:
        qs = [q for q in qs if any(q.id.startswith(i) for i in args.ids.split(","))]
    if getattr(args, "one_per_case", False):  # smoke test: every case (file set) once
        seen = set()
        qs = [q for q in qs if not (q.case in seen or seen.add(q.case))]
    if args.shard:  # "2/4": every 4th question starting at the 2nd, so teammates can split a Test run
        k, n = (int(x) for x in args.shard.split("/"))
        assert 1 <= k <= n, "--shard must look like 1/4"
        qs = qs[k - 1::n]
    if args.limit:
        qs = qs[: args.limit]
    return qs


def _load_traces(paths) -> dict[str, dict]:
    rows = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut off when a session died mid-write: that question re-runs
                    print(f"skipping a broken line in {p}", flush=True)
                    continue
                rows[r["qid"]] = r
    return rows


def _run(args, csv_name: str, out: Path):
    from .pipeline import Answer

    random.seed(args.seed)
    d = Path(args.data)
    qs = _select(args, load_questions(d / csv_name))
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "rag":
        answers, guards = run(qs, _corpus(d), _llm(args), embed_model=args.embed_model, k=args.k)
        write_usage_log(guards, out / "usage.jsonl")
        return qs, answers
    from .agent import answer_question as agent_answer

    traces = out / "traces.jsonl"
    done = _load_traces([traces]) if traces.exists() else {}
    if traces.exists():  # a session that died mid-write leaves a cut-off last line: keep only the whole ones
        raw = traces.read_text(encoding="utf-8")
        if (raw and not raw.endswith("\n")) or len(done) != sum(1 for ln in raw.splitlines() if ln.strip()):
            traces.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    todo = [q for q in qs if q.id not in done]
    if done:
        print(f"resuming {out}: {len(qs) - len(todo)} done, {len(todo)} to go", flush=True)
    corpus, llm = _corpus(d), (_llm(args) if todo else None)
    with open(traces, "a", encoding="utf-8") as tf, open(out / "usage.jsonl", "a", encoding="utf-8") as uf:
        for i, q in enumerate(todo, 1):
            t0 = time.time()
            a, g, tr = agent_answer(q, corpus, llm, Path(args.work_dir) / out.name if args.work_dir else out / "work")
            done[q.id] = {**tr.__dict__, "answer": a.answer, "evidence": a.evidence, "error": a.error,
                          "calls": g.calls, "tokens": g.tokens, "model": llm.name, "thinking": llm.thinking,
                          "seed": args.seed}
            tf.write(json.dumps(done[q.id], ensure_ascii=False) + "\n")
            uf.write("".join(json.dumps(e) + "\n" for e in g.log))
            tf.flush()
            uf.flush()
            print(f"[{i}/{len(todo)}] {q.id[:8]} {q.domain} calls={g.calls} tok={g.tokens} {time.time() - t0:.0f}s"
                  + (f" ERROR {a.error}" if a.error else ""), flush=True)
    answers = [Answer(q.id, done[q.id]["answer"], done[q.id]["evidence"], done[q.id].get("error")) for q in qs]
    return qs, answers


def _usage_summary(usage_files) -> str:
    per_q: dict[str, list[int]] = {}
    for p in usage_files:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                c = per_q.setdefault(e["qid"], [0, 0])
                c[0] += 1
                c[1] += e["gen_tokens"]
    if not per_q:
        return "no usage rows"
    return f"max calls/q={max(c for c, _ in per_q.values())} max tokens/q={max(t for _, t in per_q.values())}"


def cmd_eval(args):
    out = _out_dir(args, "eval")
    qs, answers = _run(args, "Train.csv", out)
    res = score(qs, answers)
    (out / "score.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "answers.json").write_text(json.dumps([a.__dict__ for a in answers], indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    print(_usage_summary([out / "usage.jsonl"]))
    print("saved to", out)


def _write_checked(answers, ids, path: Path, data: Path, full: bool):
    sub = write_submission(answers, path, expected_ids=ids)
    sample = data / "SampleSubmission.md"
    if sample.exists() and full:
        problems = validate_against_sample(sub, sample)
        print("format check vs SampleSubmission.md:", "OK" if not problems else problems)
    print("saved to", sub)


def cmd_submit(args):
    """Answers Test.csv (or one --shard of it). A shard writes traces only; combine shards with `merge`."""
    out = _out_dir(args, "sub")
    qs, answers = _run(args, "Test.csv", out)
    print(_usage_summary([out / "usage.jsonl"]))
    if args.shard:
        print(f"shard {args.shard} done ({len(qs)} questions) -> {out / 'traces.jsonl'}; run `merge` once all shards exist")
        return
    _write_checked(answers, [q.id for q in qs], out / "submission.md", Path(args.data), full=not (args.limit or args.ids))


def cmd_merge(args):
    """Combine the traces.jsonl of several runs/shards (in --from folders) into one Test submission."""
    from .pipeline import Answer

    dirs = [Path(p) for p in args.from_dirs.split(",") if p]
    rows = _load_traces([p / "traces.jsonl" for p in dirs])
    ids = [q.id for q in load_questions(Path(args.data) / "Test.csv")]
    missing = [i for i in ids if i not in rows]
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} Test IDs have no answer yet, e.g. {missing[:5]} (use --allow-missing to fill with the fallback)")
    models = {(r.get("model"), r.get("thinking"), r.get("seed")) for r in rows.values()}
    print("runs merged:", len(dirs), "| model/thinking/seed:", models)
    print(_usage_summary([p / "usage.jsonl" for p in dirs if (p / "usage.jsonl").exists()]))
    answers = [Answer(i, rows[i]["answer"], rows[i]["evidence"]) for i in ids if i in rows]
    if missing:
        answers += [Answer(i, "", []) for i in missing]  # submission writer fills the fallback sentence
    out = _out_dir(args, "merged")
    out.mkdir(parents=True, exist_ok=True)
    _write_checked(answers, ids, out / "submission.md", Path(args.data), full=True)


def cmd_extract(args):
    print("extracted", extract_sources(args.data), "files into", Path(args.data) / "sources")


def main(argv=None):
    p = argparse.ArgumentParser(prog="zindi_qa")
    p.add_argument("command", choices=["inspect", "extract", "eval", "submit", "merge"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs")
    p.add_argument("--llm", choices=["echo", "hf", "openai"], default="echo")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--embed-model", default=None, help="e.g. BAAI/bge-small-en-v1.5 (needs sentence-transformers)")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids", default="", help="comma-separated ID prefixes to run")
    p.add_argument("--mode", choices=["agent", "rag"], default="agent")
    p.add_argument("--thinking", action="store_true", help="Qwen3 thinking mode for the code-writing step")
    p.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto",
                   help="hf model weights; auto = fp16 on T4/P100, bf16 on newer GPUs, float32 on CPU")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", default="", help="e.g. 2/4: run every 4th question starting at the 2nd")
    p.add_argument("--one-per-case", action="store_true", help="only the first question of each case (smoke test)")
    p.add_argument("--run-name", default="", help="fixed output folder name; re-running resumes it")
    p.add_argument("--work-dir", default="", help="folder for the per-question scratch folders (default: inside the run "
                   "folder); keep it on local disk when --out is on Google Drive")
    p.add_argument("--from-dirs", default="", help="merge: comma-separated run folders holding traces.jsonl")
    p.add_argument("--allow-missing", action="store_true", help="merge: fill unanswered IDs with the fallback")
    args = p.parse_args(argv)
    {"inspect": cmd_inspect, "extract": cmd_extract, "eval": cmd_eval, "submit": cmd_submit,
     "merge": cmd_merge}[args.command](args)


if __name__ == "__main__":
    main()
