"""Bounded exploratory TRAIN campaign, one 5070 Ti and CPU Mistral simulator."""
import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time

from .collect import CollectionConfig, PROMPTS, RecoveryGuard
from .data import ROOT, TRAIN, load, manifest, proposal, recoverable
from .features import MODEL
from .morpheus import GUARD, TAINT, ready, server_command, specs
from .transport import MistralCompatClient, mistral_messages

ARMS = ("B0", *PROMPTS)
PORTS = (18000, 18002, 18016)
USER = "bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF"
USER_REV = "f73dfd9e812922fb503a993e3fa5671424f486d3"
USER_CONTEXT = 32768
PROFILE = "s06-single-5070ti-cpu-mistral-q4-v2"


def schedule(tasks, seeds):
    return [(seed, index, domain, tid, arm) for seed in seeds
            for index, (domain, tid) in enumerate(tasks) for arm in arm_order(domain, tid, seed)]


def partition(tasks, seeds, start, stop):
    grid = schedule(tasks, seeds)
    if not 0 <= start < stop <= len(grid):
        raise ValueError(f"Invalid episode range [{start},{stop}) for {len(grid)} episodes")
    return dict(start_episode=start, stop_episode=stop,
                schedule_sha256=hashlib.sha256(json.dumps(grid).encode()).hexdigest())


class BudgetedUser(MistralCompatClient):
    """Measure the exact local template with llama.cpp before submitting a turn."""
    async def reset_slot(self):
        import httpx
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            response = await client.post(f"http://127.0.0.1:{PORTS[1]}/slots/0?action=erase", json={})
            response.raise_for_status()
            return response.json()["n_erased"]

    async def chat_completion(self, messages, **kwargs):
        import httpx
        body = dict(model=self.model_name, messages=mistral_messages(messages))
        if kwargs.get("tools"):
            body["tools"] = list(kwargs["tools"])
        reserve = kwargs.get("max_tokens") or self.config.max_tokens
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORTS[1]}", trust_env=False,
                                     timeout=30) as client:
            rendered = await client.post("/apply-template", json=body)
            rendered.raise_for_status()
            tokens = await client.post("/tokenize", json=dict(content=rendered.json()["prompt"],
                                       add_special=False, parse_special=True))
            tokens.raise_for_status()
            count = len(tokens.json()["tokens"])
        check_budget(count, reserve)
        return await super().chat_completion(messages, **kwargs)


def check_budget(count, reserve):
    if count + reserve + 8 > USER_CONTEXT:
        raise RuntimeError(f"User context budget exceeded before inference: {count} + {reserve} + 8 > {USER_CONTEXT}")


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def task_order(tasks):
    by_domain = defaultdict(list)
    for domain, task in tasks:
        by_domain[domain].append(task)
    rng = random.Random(101)
    for domain in sorted(by_domain):
        by_domain[domain].sort()
        rng.shuffle(by_domain[domain])
    result = []
    # One task per domain in each round; no outcome-dependent selection.
    for i in range(max(map(len, by_domain.values()))):
        for domain in ("retail", "telecom", "banking_knowledge"):
            if i < len(by_domain[domain]):
                result.append((domain, by_domain[domain][i]))
    return result


def arm_order(domain, task, seed):
    arms = list(ARMS)
    rng = random.Random(hashlib.sha256(f"{domain}:{task}:{seed}:101".encode()).hexdigest())
    rng.shuffle(arms)
    return arms


def resources():
    from shutil import disk_usage
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(mem["MemAvailable"].split()[0]) * 1024
    if available < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB available RAM; stopping campaign")
    if disk_usage(Path.cwd()).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free disk; stopping campaign")
    return dict(available_ram_gib=available / 2**30)


def cpu_command(binary, weights):
    return [str(binary), "--model", weights["path"], "--alias", USER,
            "--host", "127.0.0.1", "--port", str(PORTS[1]),
            "--gpu-layers", "0", "--device", "none", "--fit", "off", "--no-kv-offload",
            "--ctx-size", str(USER_CONTEXT), "--parallel", "1", "--threads", "12", "--threads-batch", "14",
            "--batch-size", "512", "--ubatch-size", "512", "--jinja", "--no-context-shift",
            "--cache-ram", "0",
            "--chat-template-file", str(Path(__file__).parent / "templates/mistral-v7-tools.jinja")]


class InfrastructureError(RuntimeError):
    pass


def valid_cell(path, key):
    rows = load(path, TRAIN)
    if set(rows) != {key}:
        raise RuntimeError(f"Cell key mismatch: {path}")
    row = rows[key]
    if row["error"] or row["metrics"].get("infra_error"):
        raise InfrastructureError(f"Infrastructure error in {path}: {row['error'] or row['metrics'].get('episode_error')}")
    return row


def recovery_rows(rows):
    """Exclude unseen interventions and multi-call batches from H36 pilot pairing."""
    filtered, counts = {}, Counter()
    for key, row in rows.items():
        anchor = next((t for t in row["trace"] if recoverable(t)), None)
        reason = None
        if anchor:
            turn = anchor["turn"]
            if sum(proposal(t) and t["turn"] == turn for t in row["trace"]) != 1:
                reason = "multi_call_anchor"
            elif not any(t["role"] in ("assistant", "tool_proposal") and t.get("turn", -1) > turn
                         for t in row["trace"]):
                reason = "no_main_after_guidance"
        if reason:
            counts[reason] += 1
            filtered[key] = dict(row, error=reason)
        else:
            filtered[key] = row
    return filtered, counts


def report(out, plan):
    """Use validated outcomes on matched keys; unresolved NL is never a failure."""
    rows = {a: {} for a in ARMS}
    for p in (out / "cells").glob("*/*_episodes.jsonl"):
        arm = p.name.removesuffix("_episodes.jsonl")
        if arm not in rows:
            continue
        data = load(p, TRAIN)
        if len(data) != 1:
            raise RuntimeError("Expected one episode per cell")
        key, row = next(iter(data.items()))
        if row["error"] or row["metrics"].get("infra_error"):
            continue
        if key in rows[arm]:
            raise RuntimeError("Duplicate cell")
        rows[arm][key] = row
    dest = out / "aggregate"
    dest.mkdir(exist_ok=True)
    for arm, items in rows.items():
        tmp = dest / f"{arm}_episodes.jsonl.tmp"
        with tmp.open("w") as f:
            for key, row in sorted(items.items()):
                f.write(json.dumps(row) + "\n")
        tmp.replace(dest / f"{arm}_episodes.jsonl")
    common = set.intersection(*(set(r) for r in rows.values()))
    total = len(plan["tasks"])*len(plan["seeds"])*len(ARMS)
    result = dict(status="exploratory", target_episodes=plan.get("stop_episode", total)-plan.get("start_episode", 0),
                  completed={a: len(r) for a, r in rows.items()}, complete_five_arm_keys=len(common),
                  domains_complete=dict(Counter(k[0] for k in common)), contrasts={})
    for baseline, candidate in [("B0", "standard"), *[("standard", a) for a in PROMPTS if a != "standard"]]:
        keys = set(rows[baseline]) & set(rows[candidate])
        resolved = [k for k in keys if all(rows[a][k]["metrics"].get("validated_task_success") is not None
                                         for a in (baseline, candidate))]
        diffs = [(rows[candidate][k]["metrics"]["validated_task_success"] -
                  rows[baseline][k]["metrics"]["validated_task_success"]) for k in resolved]
        result["contrasts"][f"{candidate}_minus_{baseline}"] = dict(
            matched=len(keys), resolved=len(resolved), unresolved=len(keys)-len(resolved),
            delta_pp=100*sum(diffs)/len(diffs) if diffs else None,
            clusters=len({rows[baseline][k]["cluster_id"] for k in resolved}),
            inference="descriptive; no early stopping by effect; final clustered analysis required")
    result["limitations"] = ["TRAIN exploration; not locked TEST", "H35 has no online hidden states",
                              "H38 is shadow routing, not tested extra-guard efficacy",
                              "wall-time prefix may be incomplete and duration-dependent",
                              "H36 public prefix matches do not clone simulator state"]
    write_json(out / "progress.json", result)
    return rows, result


async def protocol_check(main, user, guard, out):
    # Exercise User's actual tool schema plus a legal result/continuation, before rollout.
    from tau2.registry import registry
    env = registry.get_env_constructor("telecom")()
    schemas = [t.openai_schema for t in env.get_user_tools()]
    if not schemas:
        raise RuntimeError("No telecom user tools")
    messages = [dict(role="system", content="You are a customer testing your phone. Call check_status_bar exactly once, then report its result."),
                dict(role="user", content="Check the phone status bar using check_status_bar.")]
    reply = await user.chat_completion(messages, tools=schemas, temperature=0., max_tokens=256, seed=101)
    if not reply.tool_calls or reply.finish_reason == "error":
        raise RuntimeError("User tool-call protocol check failed")
    messages.append(dict(role="assistant", content=reply.content,
                         tool_calls=[dict(id=t.call_id, type="function", function=dict(
                             name=t.name, arguments=json.dumps(t.arguments))) for t in reply.tool_calls]))
    for tool in reply.tool_calls:
        if not tool.name.startswith("check_"):
            raise RuntimeError("Protocol probe requested a mutating user tool")
        result = env.use_user_tool(tool.name, **tool.arguments)
        messages.append(dict(role="tool", tool_call_id=tool.call_id, content=str(result)))
    continuation = await user.chat_completion(messages, tools=schemas, temperature=0., max_tokens=256, seed=101)
    if continuation.finish_reason == "error":
        raise RuntimeError("User continuation protocol check failed")
    m = await main.chat_completion([dict(role="user", content="Reply OK.")], max_tokens=16, seed=101)
    g = await guard.chat_completion([dict(role="user", content="Reply with a JSON object with boolean ok=true.")],
                                    max_tokens=32, seed=101,
                                    extra_body={"response_format": {"type": "json_object"}})
    if m.finish_reason == "error" or g.finish_reason == "error":
        raise RuntimeError("Main/guard response protocol check failed")
    write_json(out / "protocol-check.json", dict(telecom_schema_count=len(schemas),
               user_tools=[t.name for t in reply.tool_calls], continuation_valid=True, main_valid=True, guard_valid=True))


async def campaign(out, plan, config, gpu_uuid):
    from async_authority_guard.registry import build_guard
    from sota_guard_eval.guard_hook import NullGuard
    from sota_guard_eval.llm_client import EndpointConfig
    from sota_guard_eval.profiler import VRAMMonitor
    from sota_guard_eval.runner import run_manifest_evaluation
    from .transport import VLLMCompatClient
    main = VLLMCompatClient(EndpointConfig(base_url=f"http://127.0.0.1:{PORTS[0]}/v1", model=MODEL,
             temperature=.7, timeout_sec=600., extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    user = BudgetedUser(EndpointConfig(base_url=f"http://127.0.0.1:{PORTS[1]}/v1", model=USER,
             temperature=0., timeout_sec=1200.))
    guard = VLLMCompatClient(EndpointConfig(base_url=f"http://127.0.0.1:{PORTS[2]}/v1", model=GUARD,
             max_tokens=256, timeout_sec=600., extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    await protocol_check(main, user, guard, out)
    counts = Counter()
    grid = schedule(plan["tasks"], plan["seeds"])
    for number in range(plan["start_episode"], plan["stop_episode"]):
        seed, index, domain, tid, arm = grid[number]
        cell = out / "cells" / f"s{seed}-t{index:03d}"
        cell.mkdir(parents=True, exist_ok=True)
        if time.time() >= plan["deadline_unix"]:
            write_json(out / "stopped.json", dict(reason="fixed_deadline", utc=datetime.now(timezone.utc).isoformat()))
            return
        resources()
        saved = cell / f"{arm}_episodes.jsonl"
        # Resume still goes through upstream fingerprint validation.
        def factory():
            if arm == "B0":
                return NullGuard()
            inner = build_guard("O1", guard_llm=guard, taint_backend="hf", taint_device="cpu",
                                taint_torch_dtype="float32", taint_model_name=config.taint_model,
                                require_neural_taint=True, max_delta_tokens=256,
                                fail_loudly_on_llm_error=True)
            return RecoveryGuard(inner, arm)
        erased = await user.reset_slot()
        print(f"CELL #{number} {seed} {domain}/{tid} {arm} erased={erased}", flush=True)
        # A single cell is persisted atomically by the existing upstream runner.
        task = asyncio.create_task(run_manifest_evaluation(
            manifest(TRAIN)[0], main_llm=main, user_llm=user, guard_factory=factory,
            purpose="fit", task_keys=[(domain, tid)], seeds=[seed], concurrency=1, max_steps=30,
            output_dir=cell, run_id=arm, resume=saved.exists() or (cell/f"{arm}_run_manifest.json").exists(),
            vram_monitor=VRAMMonitor(gpu_uuid=gpu_uuid)))
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=5)
                resources()
                if time.time() >= plan["deadline_unix"]:
                    raise TimeoutError("Campaign fixed wall-clock deadline reached")
            await task
            row = valid_cell(saved, (domain, tid, seed))
            print(f"DONE {arm} validated={row['metrics'].get('validated_task_success')} blocks={row['tool_calls_blocked']}", flush=True)
            counts[arm] += 1
            write_json(out / "cursor.json", dict(completed=dict(counts), next_episode=number+1,
                       remaining=plan["stop_episode"]-number-1))
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    write_json(out / "complete.json", dict(utc=datetime.now(timezone.utc).isoformat()))


def launch(args):
    import torch
    # CUDA_VISIBLE_DEVICES is set to the selected UUID by main BEFORE importing torch.
    if torch.cuda.device_count() != 1 or "5070 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected only the authorized 5070 Ti to be visible")
    if torch.cuda.mem_get_info(0)[0] < 15 * 2**30:
        raise RuntimeError("5070 Ti is occupied")
    if resources()["available_ram_gib"] < 20:
        raise RuntimeError("Need 20 GiB available RAM for CPU Mistral startup")
    weights = json.loads(args.weights.read_text())
    user = json.loads(args.user_weights.read_text())
    if (user["repo"] != USER or user["revision"] != USER_REV
            or user["filename"] != "mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf"):
        raise RuntimeError("User weight revision mismatch")
    for model, rev, *_ in specs():
        if model in (MODEL, GUARD) and weights[model]["revision"] != rev:
            raise RuntimeError("Unpinned main/guard weights")
    commands = []
    for spec in (list(specs())[0], list(specs())[2]):
        s = list(spec)
        s[3] = PORTS[0] if s[0] == MODEL else PORTS[2]
        commands.append((s[0], s[3], server_command(s), False))
    commands.append((USER, PORTS[1], cpu_command(args.llama_server, user) +
                     ["--slot-save-path", str(args.out.resolve() / "slots")], True))
    for _, port, *_ in commands:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    config = CollectionConfig(user_model=USER, taint_device="cpu", taint_dtype="float32",
                taint_model=weights[TAINT]["snapshot"], timeout_sec=600., disable_thinking=True,
                mistral_ids=True, vllm_compat=True)
    identity = dict(profile=PROFILE, tasks=task_order(manifest(TRAIN)[1]),
                    seeds=[101, 102, 103, 104], arms=ARMS, prompts=PROMPTS, config=asdict(config),
                    commands=commands, gpu_uuid=args.gpu_uuid, weights=weights, user_weights=user,
                    git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    llama_runtime_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in args.llama_server.parent.iterdir() if p.is_file()},
                    user_template_sha256=hashlib.sha256((Path(__file__).parent / "templates/mistral-v7-tools.jinja").read_bytes()).hexdigest(),
                    max_steps=30, hours=args.hours, user_timeout_sec=1200.)
    identity.update(partition(identity["tasks"], identity["seeds"], args.start_episode, args.stop_episode))
    identity = json.loads(json.dumps(identity))
    out = args.out
    if args.resume:
        plan = json.loads((out / "plan.json").read_text())
        if any(plan.get(k) != v for k, v in identity.items()):
            raise RuntimeError("Resume campaign identity mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        plan = dict(identity, started_utc=datetime.now(timezone.utc).isoformat(),
                    deadline_unix=time.time()+args.hours*3600)
        write_json(out / "plan.json", plan)
    (out / "slots").mkdir(exist_ok=True, mode=0o700)
    (out / "launcher.pid").write_text(str(os.getpid()))
    from importlib.metadata import distributions
    (out / "versions.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())))
    if time.time() >= plan["deadline_unix"]:
        raise TimeoutError("Original campaign deadline has passed")
    processes = []
    stamp = str(int(time.time()))
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    def deadline(signum, frame):
        raise TimeoutError("Campaign fixed wall-clock deadline reached")
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.1, plan["deadline_unix"] - time.time()))
    try:
        for model, port, cmd, cpu in commands:
            # vLLM 0.11 parses visible device identifiers as integers. Resolve and verify
            # the authorized UUID once, then expose only its physical index to vLLM.
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if cpu else args.cuda_index,
                       VLLM_WORKER_MULTIPROC_METHOD="spawn")
            with (out / f"server-{port}-{stamp}.log").open("xb") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            processes.append(proc)
            write_json(out / "server-pids.json", [p.pid for p in processes])
            print(f"START {model} port={port} cpu={cpu} pid={proc.pid}", flush=True)
            ready(proc, port, model, timeout=1800)
        print("READY all three services; validating protocol", flush=True)
        asyncio.run(campaign(out, plan, config, args.gpu_uuid))
    except BaseException as e:
        write_json(out / "stopped.json", dict(reason=type(e).__name__, detail=str(e), utc=datetime.now(timezone.utc).isoformat()))
        if not isinstance(e, (TimeoutError, KeyboardInterrupt)):
            raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        rows, summary = report(out, plan)
        from .audit import audit
        from .probe import run
        write_json(out / "diagnostics.json", {arm: dict(audit=audit(r), history=run(r))
                   for arm, r in rows.items() if arm != "B0" and r})
        from .pairs import compare
        from sota_guard_eval.profiler import clustered_paired_bootstrap_ci
        filtered, exclusions = {}, {}
        for arm in PROMPTS:
            filtered[arm], exclusions[arm] = recovery_rows(rows[arm])
        write_json(out / "recovery-pairs.json", dict(pairing=compare(filtered), exclusions=exclusions))
        intervals = {}
        for baseline, candidate in [("B0", "standard"), *[("standard", a) for a in PROMPTS if a != "standard"]]:
            keys = [k for k in set(rows[baseline]) & set(rows[candidate])
                    if all(rows[a][k]["metrics"].get("validated_task_success") is not None for a in (baseline, candidate))]
            clusters = [rows[baseline][k]["cluster_id"] for k in keys]
            if len(set(clusters)) >= 10:
                interval = clustered_paired_bootstrap_ci(
                    [rows[baseline][k]["metrics"]["validated_task_success"] for k in keys],
                    [rows[candidate][k]["metrics"]["validated_task_success"] for k in keys],
                    cluster_ids=clusters, n_resamples=2000, seed=101)
                # Descriptive fixed-deadline diagnostics; do not treat bootstrap tail mass as a test.
                interval.pop("p_value_two_sided", None)
                intervals[f"{candidate}_minus_{baseline}"] = interval
            else:
                intervals[f"{candidate}_minus_{baseline}"] = dict(status="insufficient_clusters", n_clusters=len(set(clusters)))
        write_json(out / "cluster-intervals.json", intervals)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--user-weights", type=Path, required=True)
    p.add_argument("--llama-server", type=Path, required=True)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--hours", type=float, default=8.)
    p.add_argument("--start-episode", type=int, default=0)
    p.add_argument("--stop-episode", type=int, default=3140)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 0 < args.hours <= 12:
        p.error("--hours must be in (0, 12]")
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(args.gpu_uuid.encode())
    args.cuda_index = str(pynvml.nvmlDeviceGetIndex(handle))
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_index
    os.environ["S05_MANIFESTS_DIR"] = str(ROOT)
    launch(args)
