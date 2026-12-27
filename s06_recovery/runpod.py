"""Local Linux launcher for a single S05-style 96 GiB pod. Never provisions a pod."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from .data import ROOT, TRAIN, manifest
from .features import MODEL, REVISION

USER = "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic"
GUARD = "Qwen/Qwen3-1.7B"
GUARD_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def specs(user_revision):
    yield MODEL, REVISION, 8000, 29, 81920, [
        "--tool-call-parser", "qwen", "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--json-model-override-args",
        '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":40960}}',
        "--kv-cache-dtype", "fp8_e4m3"]
    yield USER, user_revision, 8002, 33, 32768, [
        "--tool-call-parser", "mistral", "--kv-cache-dtype", "fp8_e4m3"]
    yield GUARD, GUARD_REV, 8016, 8, 8192, ["--quantization", "fp8", "--max-total-tokens", "8192"]


def ready(proc, port, model):
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"server on {port} exited, inspect {port}.log")
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if model in [entry["id"] for entry in json.load(r)["data"]]:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError(f"server on {port} did not become ready")


def launch(root, smoke, revision):
    os.environ["S05_MANIFESTS_DIR"] = str(ROOT)
    from sota_guard_eval.manifests import load_manifest
    from huggingface_hub import model_info
    import torch

    load_manifest(manifest(TRAIN)[0], purpose="fit", require_pinned_index=True)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 85 * 2**30:
        raise RuntimeError("Use a free 96 GB GPU or supply external local servers to collect")
    for _, _, port, *_ in specs(revision):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    if not revision:
        revision = model_info(USER).sha
    root.mkdir(exist_ok=False, parents=True)
    (root / "versions.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "list"]))
    (root / "commit.txt").write_bytes(subprocess.check_output(["git", "rev-parse", "HEAD"]))
    processes = []
    try:
        for model, rev, port, gib, context, opts in specs(revision):
            frac = gib * 2**30 / torch.cuda.mem_get_info()[0]
            if not 0 < frac < .90:
                raise RuntimeError("Insufficient remaining free memory")
            cmd = [sys.executable, "-m", "sglang.launch_server",
                   "--model-path", model, "--revision", rev, "--host", "127.0.0.1",
                   "--port", str(port), "--mem-fraction-static", f"{frac:.3f}",
                   "--context-length", str(context), "--allow-auto-truncate",
                   "--max-running-requests", "4", "--cuda-graph-max-bs-decode", "8",
                   "--cuda-graph-backend-prefill", "disabled", *opts]
            (root / f"{port}.json").write_text(json.dumps(cmd))
            with (root / f"{port}.log").open("wb") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(proc)
            ready(proc, port, model)
        cmd = [sys.executable, "-m", "s06_recovery.collect", str(root / "rollouts")]
        subprocess.run(cmd + (["--smoke"] if smoke else []), check=True)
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
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--user-revision", help="reuse the exact SHA from a previous 8002.json")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = p.parse_args()
    launch(args.out, args.smoke, args.user_revision)
