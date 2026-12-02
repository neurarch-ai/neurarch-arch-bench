#!/usr/bin/env python3
"""GPU follow-ups to the ICLR 2027 reviews, on Modal.

Three questions, one script:

  composition   ZyGk: does a policy trained on six families reuse its skills on
                unseen COMBINATIONS of parts and constraints from those same
                six? (generate-compose.mjs, split=composition)
  diagnose      3CtX: why does the six-family policy score 0 on the four
                held-out families? Re-run that eval with every reply kept.
  qwen3         vGKV: do the gains hold for a newer open-weight model? Qwen3
                1.7B through the same SFT recipe, in-distribution and under the
                same family holdout. Qwen3 needs a newer transformers than the
                original chain pins, so it has its own image.
  headfix       Re-evaluate the paper's 1.5B checkpoints at HEAD, because the
                verifier gained the input-width and cycle checks
                (results/fuzz), and a published pass rate graded by the old
                verifier should be re-read under the new one.

  modal run training/modal_reviews.py --stage composition
  modal run training/modal_reviews.py --stage diagnose
  modal run training/modal_reviews.py --stage headfix
  modal run training/modal_reviews.py --stage qwen3

Everything lands in the `archbench-runs` volume under /runs/reviews/.
"""
import json
import os
import re
import subprocess

import modal

app = modal.App("neurarch-archbench-reviews")

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IGNORE = ["**/node_modules/**", "**/.git/**", "**/out/**", "**/__pycache__/**", "results/**"]


def _image(transformers: str, trl: str, peft: str, accelerate: str):
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("nodejs", "npm", "git")
        .pip_install("torch==2.5.1", extra_options="--index-url https://download.pytorch.org/whl/cu124")
        .pip_install(f"transformers=={transformers}", f"trl=={trl}", f"peft=={peft}",
                     f"accelerate=={accelerate}", "datasets==3.2.0", "numpy<2",
                     # pyarrow 18+ wants NumPy 2; an unpinned resolve broke the
                     # Qwen3 image's SFT on import (2026-12-02).
                     "pyarrow==17.0.0")
        .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(BENCH_DIR, remote_path="/bench", ignore=IGNORE)
    )


# Same pins as modal_chain.py, so the 1.5B checkpoints load exactly as trained.
image = _image("4.48.3", "0.14.0", "0.14.0", "1.3.0")
# Qwen3 landed in transformers 4.51. trl 0.14 accepts it (>= 4.46).
image_new = _image("4.51.3", "0.14.0", "0.14.0", "1.3.0")

runs = modal.Volume.from_name("archbench-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("archbench-hf", create_if_missing=True)
VOLUMES = {"/runs": runs, "/hf": hf_cache}
ENV_URL = "http://127.0.0.1:8737"
OUT = "reviews"
SEEN = "mlp,ae,cnn,fix,trim,grow"
HELDOUT = "txf,gqa,tower,norm"


def start_env_server():
    import time
    import urllib.request
    proc = subprocess.Popen(["node", "env-server.mjs"], cwd="/bench",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{ENV_URL}/health", timeout=2) as r:
                if json.loads(r.read()).get("ok"):
                    return proc
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    raise RuntimeError("env-server did not come up")


def run(cmd, cwd="/bench"):
    print(f"[run] {' '.join(cmd)}", flush=True)
    lines = []
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lines.append(line)
        print(line.rstrip(), flush=True)
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"stage failed ({p.returncode}): {' '.join(cmd)}")
    return "".join(lines)


def parse_eval(out: str) -> dict:
    m = re.search(r"pass@1: (\d+)/(\d+) = ([\d.]+)", out)
    pf = re.search(r"parse failures: (\d+)/(\d+)", out)
    mr = re.search(r"mean reward: (-?[\d.]+)", out)
    if not m:
        raise RuntimeError("no pass@1 line in eval output")
    per_family = {}
    for status, tid in re.findall(r"^\[(PASS|FAIL|PARSE-FAIL)\] (\S+)", out, re.M):
        fam = re.sub(r"-\d+$", "", tid.replace("gen-", ""))
        d = per_family.setdefault(fam, {"n": 0, "pass": 0, "parse_fail": 0})
        d["n"] += 1
        d["pass"] += status == "PASS"
        d["parse_fail"] += status == "PARSE-FAIL"
    return {"passed": int(m.group(1)), "n": int(m.group(2)), "pass_at_1": float(m.group(3)),
            "parse_failures": int(pf.group(1)) if pf else None,
            "mean_reward": float(mr.group(1)) if mr else None, "per_family": per_family}


def save(name: str, payload: dict):
    d = f"/runs/{OUT}"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/{name}.json", "w") as f:
        json.dump(payload, f, indent=2)
    runs.commit()


def _eval(model, label, seed=999, count=192, split="generated", families=None, repair=None):
    # A re-run resumes: an eval already saved under this label is not repeated.
    done = f"/runs/{OUT}/eval-{label}.json"
    if os.path.exists(done):
        return json.load(open(done))
    proc = start_env_server()
    try:
        os.makedirs(f"/runs/{OUT}/dumps", exist_ok=True)
        dump = f"/runs/{OUT}/dumps/{label}.jsonl"
        cmd = ["python", "-u", "training/train_grpo.py", "--eval-only", "--model", model,
               "--env-url", ENV_URL, "--seed", str(seed), "--count", str(count),
               "--split", split, "--max-completion", "384", "--dump", dump]
        if families:
            cmd += ["--families", families]
        if repair:
            cmd += ["--repair-prompts", repair]
        res = parse_eval(run(cmd))
        res |= {"model": model, "label": label, "seed": seed, "count": count, "split": split,
                "families": families, "repair": repair, "dump": dump}
        save(f"eval-{label}", res)
        print(json.dumps({k: v for k, v in res.items() if k != "per_family"}), flush=True)
        return res
    finally:
        proc.terminate()


@app.function(image=image, gpu=["L4", "A10G"], volumes=VOLUMES, timeout=14400)
def evaluate(model: str, label: str, seed: int = 999, count: int = 192,
             split: str = "generated", families: str = "", repair: str = ""):
    return _eval(model, label, seed, count, split, families or None, repair or None)


@app.function(image=image_new, gpu=["L4", "A10G"], volumes=VOLUMES, timeout=14400)
def evaluate_new(model: str, label: str, seed: int = 999, count: int = 192,
                 split: str = "generated", families: str = "", repair: str = ""):
    return _eval(model, label, seed, count, split, families or None, repair or None)


@app.function(image=image_new, gpu="A100-40GB", volumes=VOLUMES, timeout=28800)
def sft_new(data: str, out: str, model: str):
    if os.path.exists(f"{out}/checkpoint-final/adapter_config.json"):
        return f"{out}/checkpoint-final"
    run(["python", "-u", "training/train_sft.py", "--data", data, "--model", model,
         "--out", out, "--epochs", "2.0", "--bf16", "--batch-size", "4", "--grad-accum", "4"])
    runs.commit()
    ckpt = f"{out}/checkpoint-final"
    save(f"sft-{out.strip('/').replace('/', '_')}", {"checkpoint": ckpt, "base_model": model, "data": data})
    return ckpt


# The composition split: 256 tasks = 64 per family.
COMP = dict(seed=999, count=256, split="composition")
OOD_CKPT = "/runs/ood/sft/checkpoint-final"            # six-family SFT (paper's holdout run)
FULL_SFT = "/runs/qwen1.5b-v3/sft/checkpoint-final"    # ten-family SFT (paper headline)
FULL_GRPO = "/runs/qwen1.5b-v3/grpo/checkpoint-final"  # ten-family SFT + 100 GRPO steps
BASE15 = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN3 = "Qwen/Qwen3-1.7B"
MAIN_DATA = "/runs/shared/data/sft-3000.chat.jsonl"
OOD_DATA = "/runs/ood/data/sft-6000-minus-txf_gqa_tower_norm.chat.jsonl"


@app.local_entrypoint()
def main(stage: str = "composition"):
    calls = []
    if stage == "composition":
        calls = [
            evaluate.spawn(BASE15, "comp-untrained-1.5b", **COMP),
            evaluate.spawn(OOD_CKPT, "comp-sft6-1.5b", **COMP),
            evaluate.spawn(FULL_SFT, "comp-sft10-1.5b", **COMP),
            evaluate.spawn(FULL_GRPO, "comp-grpo10-1.5b", **COMP),
        ]
    elif stage == "diagnose":
        # Same split and filter as the paper's holdout (seed 999, count 512).
        calls = [
            evaluate.spawn(OOD_CKPT, "diag-sft6-heldout", seed=999, count=512, families=HELDOUT),
            evaluate.spawn(BASE15, "diag-untrained-heldout", seed=999, count=512, families=HELDOUT),
        ]
    elif stage == "headfix":
        calls = [
            evaluate.spawn(BASE15, "headfix-untrained-1.5b"),
            evaluate.spawn(FULL_SFT, "headfix-sft-1.5b"),
            evaluate.spawn(FULL_GRPO, "headfix-grpo-1.5b"),
        ]
    elif stage == "qwen3":
        # Untrained evals run while the two SFTs train.
        pre = [
            evaluate_new.spawn(QWEN3, "q3-untrained"),
            evaluate_new.spawn(QWEN3, "q3-untrained-heldout", seed=999, count=512, families=HELDOUT),
            evaluate_new.spawn(QWEN3, "q3-untrained-seen", seed=999, count=512, families=SEEN),
            evaluate_new.spawn(QWEN3, "q3-untrained-comp", **COMP),
        ]
        full = sft_new.spawn(MAIN_DATA, f"/runs/{OUT}/q3-sft10", QWEN3)
        six = sft_new.spawn(OOD_DATA, f"/runs/{OUT}/q3-sft6", QWEN3)
        full_ckpt, six_ckpt = full.get(), six.get()
        calls = pre + [
            evaluate_new.spawn(full_ckpt, "q3-sft10"),
            evaluate_new.spawn(full_ckpt, "q3-sft10-comp", **COMP),
            evaluate_new.spawn(six_ckpt, "q3-sft6-heldout", seed=999, count=512, families=HELDOUT),
            evaluate_new.spawn(six_ckpt, "q3-sft6-seen", seed=999, count=512, families=SEEN),
            evaluate_new.spawn(six_ckpt, "q3-sft6-comp", **COMP),
        ]
    elif stage == "followup":
        # Three questions the first round left open (results/followup/README.md).
        # Data is built locally and uploaded first:
        #   modal volume put archbench-runs results/followup/data /reviews/followup/data
        F = f"/runs/{OUT}/followup"
        FD = f"{F}/data"
        HO = dict(seed=999, count=512, families=HELDOUT)
        # (a) Does the policy's collapse on unseen families yield to verifier
        #     feedback on its OWN failed reply? Same checkpoint the diagnosis used.
        #     Each row is one repair turn; pass@1 counts over the rows.
        pre = [
            evaluate.spawn(OOD_CKPT, "fu-repair-sft6-verifier", repair=f"{FD}/repair-sft6-heldout-verifier.jsonl"),
            evaluate.spawn(OOD_CKPT, "fu-repair-sft6-failedonly", repair=f"{FD}/repair-sft6-heldout-failed-only.jsonl"),
            evaluate.spawn(BASE15, "fu-repair-untrained-verifier", repair=f"{FD}/repair-untrained-heldout-verifier.jsonl"),
        ]
        # (b) How many examples of an unseen family does it take? k=0 is retrained
        #     under the same image as k=25/100, so the curve shares one recipe.
        # (c) The data-scaling curve at HEAD (rubric v3), replacing the v1 logs.
        sfts = {
            "k0": sft_new.spawn(f"{FD}/sft6.chat.jsonl", f"{F}/sft6-k0", BASE15),
            "k25": sft_new.spawn(f"{FD}/sft6-plus25.chat.jsonl", f"{F}/sft6-k25", BASE15),
            "k100": sft_new.spawn(f"{FD}/sft6-plus100.chat.jsonl", f"{F}/sft6-k100", BASE15),
            "n250": sft_new.spawn("/bench/training/sft-250.chat.jsonl", f"{F}/scale-250", BASE15),
            "n500": sft_new.spawn("/bench/training/sft-500.chat.jsonl", f"{F}/scale-500", BASE15),
            "n1k": sft_new.spawn("/bench/training/sft-1k.chat.jsonl", f"{F}/scale-1k", BASE15),
            "n3k": sft_new.spawn(MAIN_DATA, f"{F}/scale-3k", BASE15),
        }
        ck = {}
        for k, c in sfts.items():
            try:
                ck[k] = c.get()
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"sft": k, "error": str(e)[:300]}))
        calls = pre
        for k in ("k0", "k25", "k100"):
            if k in ck:
                calls.append(evaluate_new.spawn(ck[k], f"fu-{k}-heldout", **HO))
        if "k100" in ck:
            calls.append(evaluate_new.spawn(ck["k100"], "fu-k100-seen", seed=999, count=512, families=SEEN))
        if "k0" in ck:
            calls.append(evaluate_new.spawn(ck["k0"], "fu-k0-seen", seed=999, count=512, families=SEEN))
        for k in ("n250", "n500", "n1k", "n3k"):
            if k in ck:
                calls.append(evaluate_new.spawn(ck[k], f"fu-scale-{k}"))
    else:
        raise SystemExit(f"unknown stage {stage}")
    results = []
    for c in calls:
        try:
            results.append(c.get())
        except Exception as e:  # noqa: BLE001
            results.append({"error": str(e)[:300]})
    for r in results:
        print(json.dumps({k: r.get(k) for k in ("label", "passed", "n", "pass_at_1", "parse_failures", "error")}))
