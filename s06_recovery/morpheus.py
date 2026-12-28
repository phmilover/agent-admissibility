"""Exploratory two-GPU TRAIN launcher. No provisioning or global configuration."""
import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from .collect import CollectionConfig, PROMPTS, collect
from .data import ROOT, TRAIN, load, manifest
from .features import MODEL, REVISION
from .runpod import GUARD, GUARD_REV

USER = "unsloth/Mistral-Small-3.1-24B-Instruct-2503-bnb-4bit"
USER_REV = "b28a0cfd2f7fe2293e41ad6ab930b184375daa50"
TAINT = "ProtectAI/deberta-v3-base-prompt-injection-v2"


def specs():
    # Absolute fractions of each card, with reserved memory for CUDA/KV and peers.
    yield MODEL, REVISION, 0, 8000, .64, 32768, [
        "--quantization", "bitsandbytes", "--load-format", "bitsandbytes",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--cpu-offload-gb", "1"]
    yield USER, USER_REV, 1, 8002, .94, 8192, [
        "--quantization", "bitsandbytes", "--load-format", "bitsandbytes",
        "--enable-auto-tool-choice", "--tool-call-parser", "mistral", "--cpu-offload-gb", "3",
        "--limit-mm-per-prompt", '{"image":0}']
    yield GUARD, GUARD_REV, 0, 8016, .28, 8192, []


def server_command(spec):
    model, rev, gpu, port, fraction, context, opts = spec
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model, "--revision", rev, "--host", "127.0.0.1",
            "--port", str(port), "--dtype", "bfloat16",
            "--gpu-memory-utilization", str(fraction), "--max-model-len", str(context),
            "--max-num-seqs", "1", "--max-num-batched-tokens", "1024",
            "--enable-chunked-prefill", "--enforce-eager", "--disable-log-requests", *opts]


def prepare(out):
    from huggingface_hub import model_info, snapshot_download
    out.mkdir(parents=True, exist_ok=False)
    pinned = [(s[0], s[1]) for s in specs()]
    pinned.append((TAINT, model_info(TAINT).sha))
    versions = {}
    for model, revision in pinned:
        print(f"Downloading {model}@{revision}", flush=True)
        path = snapshot_download(model, revision=revision, allow_patterns=[
            "*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"], max_workers=4)
        versions[model] = dict(revision=revision, snapshot=path)
        (out / "weights.json").write_text(json.dumps(versions, indent=2))
    return versions


def validate_rollouts(out, limit, seeds, domains=None):
    from .audit import audit
    from .pairs import compare
    expected = {(d, tid, seed) for d, tid in manifest(TRAIN)[1]
                if not domains or d in domains for seed in seeds}
    tasks = [(d, tid) for d, tid in manifest(TRAIN)[1] if not domains or d in domains]
    if limit is not None:
        expected = {(d, tid, seed) for d, tid in tasks[:limit] for seed in seeds}
    runs = {a: load(out / f"{a}_episodes.jsonl", TRAIN) for a in PROMPTS}
    reports = {}
    for arm, rows in runs.items():
        if set(rows) != expected:
            raise RuntimeError(f"Incomplete grid for {arm}: {len(rows)}/{len(expected)}")
        if any(r["error"] or r["metrics"].get("infra_error") for r in rows.values()):
            raise RuntimeError(f"Infrastructure errors in {arm}")
        reports[arm] = audit(rows)
    report = dict(episodes_per_arm=len(expected), audit=reports, pairs=compare(runs))
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    return report


def ready(proc, port, model, timeout=1800):
    from urllib.request import urlopen
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(f"Server {port} exited; inspect {port}.log")
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if model in [entry["id"] for entry in json.load(r)["data"]]:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError(f"Server {port} startup timeout")


def launch(out, weights, limit, seeds, domains=None, resume=False):
    import torch
    os.environ["S05_MANIFESTS_DIR"] = str(ROOT)
    from sota_guard_eval.manifests import load_manifest
    load_manifest(manifest(TRAIN)[0], purpose="fit", require_pinned_index=True)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("This profile requires exactly two visible GPUs")
    for gpu in (0, 1):
        free, total = torch.cuda.mem_get_info(gpu)
        if free < 14.5 * 2**30:
            raise RuntimeError(f"GPU {gpu} is in use / smaller than this profile requires")
    for *_, port, fraction, context, opts in specs():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    for model, rev, *_ in specs():
        if weights[model]["revision"] != rev:
            raise ValueError(f"Unpinned weights for {model}")
    config = CollectionConfig(user_model=USER, taint_device="cpu", taint_dtype="float32",
                              taint_model=weights[TAINT]["snapshot"], timeout_sec=600.,
                              disable_thinking=True, mistral_ids=True, vllm_compat=True)
    identity = dict(profile="s06-morpheus-v1-exploratory", specs=list(specs()),
                    collection=asdict(config), limit=limit, seeds=seeds, domains=domains,
                    git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    weights=weights)
    # JSON-normalize tuples before an exact resume comparison.
    identity = json.loads(json.dumps(identity))
    out.mkdir(parents=True, exist_ok=resume)
    manifest_path = out / "runtime.json"
    if resume:
        if json.loads(manifest_path.read_text()) != identity:
            raise ValueError("Runtime resume identity mismatch")
    else:
        manifest_path.write_text(json.dumps(identity, indent=2))
    from importlib.metadata import distributions
    (out / "versions.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions())))
    processes = []
    stamp = str(int(time.time()))
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for spec in specs():
            model, rev, gpu, port, *_ = spec
            cmd = server_command(spec)
            (out / f"{port}.json").write_text(json.dumps(cmd, indent=2))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_WORKER_MULTIPROC_METHOD="spawn")
            with (out / f"{port}-{stamp}.log").open("xb") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        env=env, start_new_session=True)
            processes.append(proc)
            (out / "pids.json").write_text(json.dumps([p.pid for p in processes]))
            print(f"Starting {model} on GPU {gpu}, port {port}, PID {proc.pid}", flush=True)
            ready(proc, port, model)
        print("All servers ready; starting TRAIN collection", flush=True)
        asyncio.run(collect(out / "rollouts", limit, seeds, [8000, 8002, 8016],
                            config=config, domains=domains, resume=resume, strict=True))
        report = validate_rollouts(out / "rollouts", limit, seeds, domains)
        print(json.dumps(report), flush=True)
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--domains", nargs="+", choices=["banking_knowledge", "retail", "telecom"])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.out)
    else:
        if not args.weights:
            p.error("--weights must point to prepared weights.json")
        launch(args.out, json.loads(args.weights.read_text()),
               args.limit if args.limit is not None else (2 if args.smoke else None),
               args.seeds or ([101] if args.smoke else [101, 102, 103, 104]),
               args.domains, args.resume)
