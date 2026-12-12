"""Kaggle notebook setup in one call, so every notebook cell can stay a single line.

    import sys; sys.path.insert(0, "/kaggle/working/code/src")
    from zindi_qa.kaggle_setup import setup; DATA, OUT, BASE = setup()
    from zindi_qa.cli import main; main(["eval", *BASE, "--run-name", "train_fast"])
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

COMPETITION_FILES = ["Train.csv", "Test.csv", "SourceManifest.csv", "SampleSubmission.md"]


# Kaggle smoke run 2 (T4, 155 Test questions, code 1a5fe173): model calls and generated tokens per question, and
# wall seconds per question. A code-step prompt is about 3,500 tokens; running the code adds a few seconds.
SMOKE_WORKLOAD = {"calls": 2.97, "gen_tokens": 624, "prompt_tokens": 3500, "other_s": 6, "t4_s": 38.5}


def _cpu_info(torch) -> str:
    ram = ""
    try:
        ram = f", {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30:.0f} GB RAM"
    except (ValueError, OSError, AttributeError):  # not on Linux
        pass
    cap = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", lambda: "?")()
    return f"{os.cpu_count()} CPU threads, torch uses {torch.get_num_threads()}{ram}, CPU features {cap}"


def report_gpu():
    try:
        import torch
    except ImportError:
        print("GPU: torch not installed")
        return
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print(f"GPU: NONE, so the model runs on the CPU ({_cpu_info(torch)}).\n"
              "     On a GPU notebook, turn on the GPU accelerator. On a TPU machine, run cell 2b (speed check) next.")


def speed_check(model: str = "Qwen/Qwen3-1.7B", dtypes=("float32", "bfloat16"), n_questions: int = 600,
                session_h: float = 11.0, weekly_h: float = 20.0) -> str:
    """Time the model on this machine for each dtype (a 1024-token prompt, then 32 new tokens), estimate a full Test
    run from the smoke-run workload, print it, and return the faster dtype for --dtype."""
    import math
    import time

    import torch

    from .llm import TransformersLLM

    w = SMOKE_WORKLOAD
    print("machine:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else _cpu_info(torch), flush=True)
    results = {}
    for name in dtypes:
        t0 = time.time()
        llm = TransformersLLM(model, dtype=name)
        loaded = time.time() - t0
        ids = llm.tok("The quick brown fox jumps over the lazy dog. " * 200, return_tensors="pt")["input_ids"][:, :1024]
        ids = ids.to(llm.model.device)

        def timed(n: int) -> float:
            t = time.time()
            with torch.no_grad():
                llm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                                   do_sample=False, pad_token_id=llm.tok.eos_token_id)
            return time.time() - t

        timed(2)  # warm-up
        prefill = timed(1)
        tok_s = 32 / max(timed(33) - prefill, 1e-6)
        per_q = w["calls"] * prefill * w["prompt_tokens"] / 1024 + w["gen_tokens"] / tok_s + w["other_s"]
        hours = n_questions * per_q / 3600
        results[name] = hours
        print(f"{name:9s}: model loaded in {loaded:.0f} s; 1024-token prompt read in {prefill:.1f} s; {tok_s:.1f} new tokens/s"
              f" -> about {per_q:.0f} s per question -> {hours:.1f} h for {n_questions} Test questions", flush=True)
        TransformersLLM._loaded.clear()  # free the weights before loading the next dtype
        del llm
    best = min(results, key=results.get)
    hours = results[best]
    print(f"\nfor comparison, the Kaggle T4 took {w['t4_s']:.0f} s per question ({n_questions * w['t4_s'] / 3600:.1f} h)")
    print(f"faster here: {best}. Set CPU_DTYPE = \"{best}\" in cell 2b for the Test run.")
    if hours > weekly_h:
        print(f"VERDICT: too slow. {hours:.0f} h is more than a week's TPU hours (Kaggle: about {weekly_h:.0f}); use a GPU instead.")
    else:
        k = max(1, math.ceil(hours / session_h))
        plan = 'SHARD = "1/1"' if k == 1 else f'SHARD = "1/{k}" ... "{k}/{k}", one session each (up to 12 h per session)'
        print(f"VERDICT: workable. {plan}; about {hours / k:.1f} h per session.")
    return best


def setup(model: str = "Qwen/Qwen3-1.7B", seed: int = 42, inp: str = "/kaggle/input", work: str = "/kaggle/working"):
    """Copy the competition data from the attached Kaggle dataset into a writable folder (hard links need that)
    and return (DATA, OUT, BASE), where BASE holds the CLI arguments every run shares."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch touches the GPU
    os.environ.setdefault("HF_HOME", str(Path(work) / "hf"))
    os.environ.setdefault("USE_TORCH_XLA", "0")  # TPU machines: keep transformers off torch_xla; the model runs on the CPU
    from .data_io import extract_sources

    inp_dir, data, out = Path(inp), Path(work) / "data", Path(work) / "outputs"
    manifest = next(inp_dir.rglob("SourceManifest.csv"))
    data.mkdir(parents=True, exist_ok=True)
    for f in COMPETITION_FILES:
        shutil.copy(manifest.parent / f, data / f)
    if not (data / "sources").exists():
        zips = list(inp_dir.rglob("SourceMaterials.zip"))
        if zips:
            shutil.copy(zips[0], data / "SourceMaterials.zip")
            print("extracted", extract_sources(data))
        else:  # Kaggle unpacked the zip on upload: copy the folder holding the SRC_* files
            src = next(p.parent for p in inp_dir.rglob("SRC_*") if p.parent.name == "sources")
            shutil.copytree(src, data / "sources")
    n = sum(1 for p in (data / "sources").rglob("*") if p.is_file())
    print(f"source files: {n} (188 listed; Kaggle shows 200 because it unpacks the 2 seremban zips)")
    report_gpu()
    base =["--data", str(data), "--out", str(out), "--llm", "hf", "--model", model, "--seed", str(seed)]
    return data, out, base
