# Pragmatic interpretability campaign

The common question is whether a measurable model signal helps diagnose an incorrect proposed action after a dialogue update and whether that diagnostic earns its inference cost. The first hand-written Sakana task tests signed output-logit contrasts under equivalent label mappings. Sources, limitations, and per-hypothesis deployment decisions belong in the campaign report.

## Running the shared research campaign

The [research board](../BLACKBOARD.md) records the current question and worker assignments. The [campaign report](../experiments/pragmatic-report.md) carries the decision for each transfer. Every transfer starts with a published method, a concrete field in the dialogue platform, a baseline and the observation that could overturn the proposed use.

The campaign coordinator chooses the research question and interprets the business outcome. A task coordinator builds a development environment, starts Sakana investigation workers in isolated containers and freezes a candidate before opening held-out outputs. An evidence reviewer independently establishes what the customer said and which turns support the claim. A GPU operator runs the pinned model on a single rented pod, archives raw choices and records the verified shutdown. An external evaluator measures the frozen programs and replays eligible native tool calls against the actual platform handler. These roles can run in parallel while the question, rubric and test data stay fixed.

| Transfer to reproduce | Framework work | External check |
|---|---|---|
| Identify which NPS score the customer retained | Two coding workers competed on 72 distinct development histories. One valid candidate passed its harness. [Task and frozen selection](../experiments/nps-self-repair/sakana/RESULTS.md) | Compare with the first and last number, free model responses, forced calls and the concrete score passed to the NPS handler. [NPS outcomes](../experiments/nps-self-repair/RESULTS.md) |
| Separate a fresh bank request from a past request | Two workers produced valid executable rules. Both failed the formal improvement target. [Task and scores](../experiments/authorization-scope/sakana/RESULTS.md) | Score the unchanged rules and native 27B answers on disjoint human roleplays. A correct turn number can still support the wrong operation. [NatCS outcomes](../experiments/authorization-scope/model/RESULTS.md) |
| Track an updated field in human booking dialogues | Workers receive only synthetic English development prefixes. [Worker assignment](../experiments/nps-self-repair/external/sakana/WORK.md) | Use a sealed human-dialogue test to measure source accuracy, role visibility and preservation of unchanged values. [Preregistered external test](../experiments/nps-self-repair/external/model/PROTOCOL.md) |

Keep the formal result of the Sakana harness and the independently measured business outcome in the report. An investigation can fail its optimization target while generating a valuable regression example. An external evaluator may also find that a simple baseline matches a successful candidate.

## Reproduce the framework pilot

The implementation follows the [Sakana task contract](https://github.com/SakanaAI/AI-Scientist-v3/blob/f8ae47d324edcb6c0d430552f1c7729748c0d411/skills/setup-task/references/harness-contract.md). A coordinator freezes the evaluator and approves a mechanism and test, investigation workers implement individual candidates, and an independent reviewer recomputes predictions. Start with two CPU workers for cached features. Queue new GPU feature extraction on the single research Pod. The current task ships development data only.

Run these commands from a checkout of Sakana at f8ae47d324edcb6c0d430552f1c7729748c0d411. Set TASK to the absolute path of this project's campaign/task. Set AGENTIC_TEMP_ROOT to an existing writable directory whose path has no symbolic links.

```sh
uv sync --frozen
uv run agsci run "$TASK" --dry-run agent.name=codex execution.phases=investigation \
  investigation.execution.workers=2 investigation.execution.max_idea_cycles=2 \
  investigation.execution.harness_evaluated_attempts=true
```

For agent execution the upstream Docker agent image and a configured coding-agent credential are required. The dry run, evaluator and nine replay variants were verified locally. From this research checkout run `python3 campaign/replay/compare.py` to recreate [the scores](replay/results.jsonl). Frozen margins come from project commit 14b792d4a37bea5ba7fe46b76bdacf7cc95ced6a, path `experiments/slot_confirm/predictions.json`. The 12 pairs were already examined in E05. Replaying margins measures label-order sensitivity at scoring time. It cannot identify an internal causal mechanism or estimate live customer error rates.

## Pilot finding

When the prompt included the candidate call, averaging signed margins from the two label orders changed fully correct pairs from 6/12 to 7/12, false holds from 3 to 3 and false allows from 5 to 4. In the prompt that explicitly requested slot checks, averaging changed fully correct pairs from 8 to 1 and false holds from 4 to 11. Label-order sensitivity is a low-cost *offline* diagnostic before adopting a verifier. These exposed examples provide insufficient evidence to buy the extra inference pass in production.

## Execute two isolated investigation workers

The investigation-only Dockerfile installs Python, Codex and Sakana's pinned Headless CLI. From the campaign directory build it with `docker build -f Dockerfile.investigate -t agentic-scientist/interp-investigate:f8ae47d .`. Then run `./run-investigation.sh /path/to/AI-Scientist-v3 /path/to/run-directory` with the upstream frozen virtual environment installed. This seeds only the authorized Codex login into an ephemeral auth root, disables the Docker socket mount, uses a bridged network, and provides each worker a separate memory. Retain the protected run directory privately.

On macOS, install Bash 5 (`brew install bash`) and place its bin directory ahead of /bin on PATH. The investigation launcher invokes host wrappers with Bash's mapfile builtin before starting Docker. Sakana's optional descriptor-based Git checkpoint sidecar can degrade on macOS. Preserve run artifacts and record the data and code revisions directly.

The pinned container CLI and the Mac host CLI advertise different model catalogs for the same login. The launcher selects gpt-5.6-sol from the pinned container's catalog. Override with AGSCI_CODEX_MODEL when the container account or version changes.

The two run04 workers proposed the same family. The first correctly averaged the already signed slot margins, scoring 1/12 complete pairs with 11 false holds and one false allow. The second subtracted the already aligned reversed margin and allowed ties. This double sign change measures encoding sensitivity and allowed all pending calls, including 12/12 invalid calls. The source GPU collection code negates the raw token-order margin once for reversed labels (project revision 14b792d, experiments/slot_confirm/run.py, lines 46–51). An independent replay and Sakana's sealed evaluator agreed exactly after fixing the Docker image's entrypoint and Python path. The original automated attempt reached candidate generation but its evaluator failed to start. [Candidates and portable evidence manifest](replay/agents/manifest.json)

With the corrected image, run06 automatically generated and evaluated two additional workers' candidates in sealed sandboxes. Both returned valid predictions. The first scored 2/12 complete pairs, with ten false holds and one false allow. The second scored 5/12, with three false holds and six false allows, and also inverted the already signed reversed margin. The baseline remained best (6/12, three false holds, five false allows). The upper-level pipeline validator looked one directory above the multi-worker manifest and exited with code 2. Subsequent campaigns use the upstream investigation entrypoint directly. Complete source hashes and evaluation receipts are included in the portable manifest above.
