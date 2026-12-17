"""Blind signed AtP, an exhaustive exact grid, then cost of three deployable schedules."""

import argparse, fcntl, hashlib, itertools, json, statistics, time
from pathlib import Path
import torch

MODEL = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
GRID = "1974f984646b0ac2ab5baf4637aa4046422b911a0888b953bb8bc0fa230a9d3d"
FOLDS = "1721aef74442cbe16ba31faffbd55fecba034bd89e698dd23ddc30e0d5a79b92"
LAYERS = (9, 18, 27)
ALL = tuple(itertools.product(LAYERS, range(3)))
ANCHOR = (18, 1)
SITES = tuple(s for s in ALL if s != ANCHOR)


def name(s):
    return f"{s[0]}-{s[1]}"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(p, data):
    f = p.with_name(p.name + ".part")
    f.write_bytes(data)
    f.replace(p)


def packed(v):
    return json.dumps(
        v, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def read(p, h):
    data = p.read_bytes()
    if sha(data) != h:
        raise ValueError("Wrong pinned input " + p.name)
    return list(map(json.loads, data.splitlines()))


def seal(p, rows):
    data = b"".join(packed(r) + b"\n" for r in rows)
    atomic(p, data)
    atomic(p.with_suffix(".sha256"), sha(data).encode() + b"\n")
    return sha(data)


def tensor_output(x):
    return x[0] if isinstance(x, tuple) else x


def replace_output(x, h):
    return (h, *x[1:]) if isinstance(x, tuple) else h


def margin(model, row):
    x = torch.tensor(row["tokens"], dtype=torch.long, device=model.device)
    mask = torch.ones_like(x)
    h = model.model(
        input_ids=x, attention_mask=mask, use_cache=False
    ).last_hidden_state[:, -1]
    z = model.lm_head(h).float()
    a, b = row["bool_ids"]
    return z[:, a] - z[:, b]


def forecast(model, row):
    hs = {}
    hooks = []

    def capture(layer):
        def fn(mod, inp, out):
            h = tensor_output(out)
            if layer == LAYERS[0]:
                # We only need derivatives with respect to layer 9 and its descendants.
                h = h.detach().requires_grad_(True)
                hs[layer] = h
                return replace_output(out, h)
            hs[layer] = h

        return fn

    try:
        for l in LAYERS:
            hooks.append(model.model.layers[l - 1].register_forward_hook(capture(l)))
        with torch.enable_grad():
            m = margin(model, row)
            grad = torch.autograd.grad(m.sum(), [hs[l] for l in LAYERS])
            vals = {}
            norm = {}
            for l, g in zip(LAYERS, grad):
                h = hs[l].detach()[:, row["pos"]].float()
                delta = h.flip(0) - h
                est = (g.detach()[:, row["pos"]].float() * delta).sum(-1)
                magnitude = delta.norm(dim=-1)
                for k in range(3):
                    vals[name((l, k))] = est[:, k].tolist()
                    norm[name((l, k))] = magnitude[:, k].tolist()
            return dict(id=row["id"], base=m.tolist(), signed=vals, norm=norm)
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def exact(model, row, layer=None, pos=None):
    if layer is None:
        return margin(model, row).tolist()

    def swap(mod, inp, out):
        original = tensor_output(out)
        h = original.clone()
        h[:, pos] = original[:, pos].flip(0)
        return replace_output(out, h)

    handle = model.model.layers[layer - 1].register_forward_hook(swap)
    try:
        return margin(model, row).tolist()
    finally:
        handle.remove()


def rank(scores):
    return sorted(SITES, key=lambda s: (-scores[name(s)], s))


def size_by_site(pred, field):
    return {
        name(s): statistics.mean(abs(v) for p in pred for v in p[field][name(s)])
        for s in SITES
    }


def run_method(model, group, method, fixed=None):
    if method == "gradient":
        pred = [forecast(model, r) for r in group]
        selected = rank(size_by_site(pred, "signed"))[:2]
        base = [r["base"] for r in pred]
    else:
        selected = SITES if method == "all" else fixed
        base = [exact(model, r) for r in group]
    output = []
    for r, b in zip(group, base):
        effects = {
            name(s): [v - u for v, u in zip(exact(model, r, s[0], r["pos"][s[1]]), b)]
            for s in selected
        }
        output.append(dict(id=r["id"], base=b, effect=effects))
    return output


def main():
    from transformers import AutoModelForCausalLM
    import transformers

    p = argparse.ArgumentParser()
    p.add_argument("grid", type=Path)
    p.add_argument("folds", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need one BF16 CUDA device")
    if torch.__version__ != "2.8.0+cu129" or transformers.__version__ != "4.53.3":
        raise RuntimeError("Dependency revisions differ from XIV")
    rows = read(a.grid, GRID)
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    assert (
        len(rows) == len({r["id"] for r in rows}) == 64
        and len(groups) == 32
        and all(len(g) == 2 for g in groups.values())
    )
    a.out.mkdir(parents=True, exist_ok=True)
    joblock = (a.out / "run.lock").open("a")
    fcntl.flock(joblock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(
        grid=GRID,
        folds=FOLDS,
        model=MODEL,
        revision=REV,
        torch=torch.__version__,
        transformers=transformers.__version__,
        runner=sha(Path(__file__).read_bytes()),
        gpu=torch.cuda.get_device_name(),
        sites=[name(s) for s in SITES],
        repeats=2,
    )
    if (a.out / "manifest.json").exists() and (
        a.out / "manifest.json"
    ).read_bytes() != packed(manifest):
        raise ValueError("Cannot resume a different job")
    atomic(a.out / "manifest.json", packed(manifest))
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
        .requires_grad_(False)
    )
    assert (
        len(model.model.layers) == 36
        and next(model.parameters()).dtype == torch.bfloat16
    )

    self_row = dict(rows[0], tokens=[rows[0]["tokens"][0]] * 2)
    self_pred = forecast(model, self_row)
    self_base = exact(model, self_row)
    self_error = max(
        abs(y - x)
        for x, y in zip(self_base, exact(model, self_row, 18, self_row["pos"][1]))
    )
    grad_error = max(abs(x) for v in self_pred["signed"].values() for x in v)
    atomic(
        a.out / "self-control.json",
        packed(dict(exact_max_abs=self_error, approx_max_abs=grad_error)),
    )
    if max(self_error, grad_error) > 0.12:
        raise ValueError("Self intervention changed readout")

    def checkpoints(stage, items, fn):
        path = a.out / stage
        path.mkdir(exist_ok=True)
        results = []
        for i, (ident, data) in enumerate(items):
            fp = path / (ident + ".json")
            if not fp.exists():
                atomic(fp, packed(fn(data)))
            results.append(json.loads(fp.read_bytes()))
            if i % 8 == 7:
                print(stage, i + 1, flush=True)
        return results

    forecast_rows = checkpoints(
        "forecast-cache", [(r["id"], r) for r in rows], lambda r: forecast(model, r)
    )
    seal(a.out / "forecasts.jsonl", forecast_rows)

    def exact_grid(r):
        b = exact(model, r)
        effects = {
            name(s): [v - u for v, u in zip(exact(model, r, s[0], r["pos"][s[1]]), b)]
            for s in ALL
        }
        pre = exact(model, r, 18, r["pre"])
        fin = exact(model, r, 36, len(r["tokens"][0]) - 1)
        if (
            max(abs(x - y) for x, y in zip(pre, b)) > 0.12
            or max(abs(x - y) for x, y in zip(fin, reversed(b))) > 0.02
        ):
            raise ValueError("Control failed")
        return dict(id=r["id"], base=b, effect=effects, pre=pre, final=fin)

    exact_rows = checkpoints("exact-cache", [(r["id"], r) for r in rows], exact_grid)
    seal(a.out / "exact.jsonl", exact_rows)
    # The timing fold map is opened only after the two immutable measurement files exist.
    plan = {r["group"]: r for r in read(a.folds, FOLDS)}
    assert plan.keys() == groups.keys()
    exact_map = {r["id"]: r for r in exact_rows}
    fixed = {}
    for strata in {r["stratum"] for r in plan.values()}:
        dev = [
            exact_map[r["id"]]
            for g, rs in groups.items()
            if plan[g]["calibration"] and plan[g]["stratum"] == strata
            for r in rs
        ]
        assert len(dev) == 16
        fixed[strata] = rank(size_by_site(dev, "effect"))[:2]
    first = next(iter(groups.values()))
    warm_fixed = (SITES[0], SITES[-1])
    for alg in ("all", "gradient", "fixed"):
        run_method(model, first, alg, warm_fixed)
    torch.cuda.synchronize()
    timed = []
    for repeat in range(2):
        ordered = list(groups.items())
        if repeat:
            ordered.reverse()
        schedule = tuple(itertools.permutations(("all", "gradient", "fixed")))

        def bench(item):
            idx, g, rs = item
            chosen = fixed[plan[g]["stratum"]]
            samples = []
            for alg in schedule[(idx + repeat * 3) % len(schedule)]:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = run_method(model, rs, alg, chosen)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated()
                for r in result:
                    for s, v in r["effect"].items():
                        ref = exact_map[r["id"]]["effect"][s]
                        if max(abs(x - y) for x, y in zip(v, ref)) > 0.12:
                            raise ValueError("Timed method disagrees with exact")
                samples.append(
                    dict(
                        group=g,
                        repeat=repeat,
                        method=alg,
                        seconds=elapsed,
                        peak_bytes=peak,
                        sites=list(result[0]["effect"]),
                    )
                )
            return samples

        timed.extend(
            v
            for group in checkpoints(
                "timing-cache",
                [(f"{repeat}-{g}", (i, g, rs)) for i, (g, rs) in enumerate(ordered)],
                bench,
            )
            for v in group
        )
    seal(a.out / "timing.jsonl", timed)
    print("sealed forecasts, exact and timing", flush=True)


if __name__ == "__main__":
    main()
