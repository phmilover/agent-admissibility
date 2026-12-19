#!/usr/bin/env python3
"""Build the unified, progressive-disclosure hypothesis registry.

Generates three synchronized artifacts under registry/:
  - registry/hypotheses.jsonl : canonical 1-object-per-line ledger (all eras)
  - registry/hypotheses.tsv   : flat grep/awk-friendly 1-line index
  - registry/INDEX.md         : compact (<8 KB) routing map for AI agents

Zero external dependencies. Run from repo root:
  python3 scripts/build_hypothesis_registry.py
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "registry"


def clean(text: str, max_len: int = 320) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = text.replace("\t", " ")
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def infer_tags(*parts: str) -> list[str]:
    blob = " ".join(parts).lower()
    vocab = {
        "barge-in": ["barge-in", "barge_in", "перебиван", "interrupted"],
        "asr": ["asr", "оговорк", "распознаван", "streaming", "потоков"],
        "crm": ["crm", "выписк", "подсказк", "hint", "источник", "provenance"],
        "finish": ["finish", "pre-commit", "unified", "hmac", "witness", "alg. 5", "alg5"],
        "speech": ["speech", "реч", "эхо", "echo", "отказ", "refusal", "прописн", "числительн", "3-м лице", "третьего лица"],
        "pragmatics": ["pragmat", "прагматик", "бэкченел", "backchannel", "смежн", "adjacency", "circa", "косвенн", "уточнен"],
        "mechinterp": ["nnsight", "проб", "probe", "активац", "слой", "layer", "cast", "v-steer", "scar", "нейрон", "neuron", "cossim", "sae", "patching"],
        "logits": ["logit", "логит", "маск", "mask", "decode", "декодир"],
        "verifier": ["056", "pet", "gemma", "верификатор", "судья", "judge", "062", "roberta", "0.5b", "1.5b"],
        "ood": ["ood", "zero-shot", "перенос", "ru_ood", "русск", "кросс"],
        "attribution": ["contextcite", "diagnostic", "source_turn", "локализац", "атрибуц", "цитат"],
        "32b_moe": ["32b", "30b", "moe", "a3b"],
    }
    found = [tag for tag, kws in vocab.items() if any(kw in blob for kw in kws)]
    return found[:8]


def parse_formal_cards() -> list[dict]:
    records = []
    status_map = {
        "подтверждена": "confirmed",
        "опровергнута": "refuted",
        "отложена": "deferred",
        "проверяется": "in_progress",
        "готова к проверке": "ready",
        "черновик": "draft",
    }
    eng_ids = {"H09", "H13", "H14", "H19", "H27", "H30", "H31"}
    for path in sorted(glob.glob(str(ROOT / "hypotheses" / "H*.md"))):
        rel = os.path.relpath(path, ROOT)
        txt = Path(path).read_text(encoding="utf-8")
        fm = {}
        m_fm = re.match(r"^---\n(.*?)\n---\n", txt, re.S)
        body = txt
        if m_fm:
            body = txt[m_fm.end() :]
            for line in m_fm.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    fm[k.strip()] = v.strip().strip('"').strip("'")
        hid = fm.get("id") or Path(path).stem
        title = fm.get("title", hid)
        raw_status = fm.get("status", "draft").lower()
        status = status_map.get(raw_status, raw_status)
        hnum = int(re.sub(r"\D", "", hid) or "0")
        if hnum <= 5:
            era = "wave1_s01"
        elif hnum <= 12:
            era = "wave2_s02"
        elif hnum <= 26:
            era = "wave3_s03"
        else:
            era = "wave4_s04"

        def grab_section(label: str) -> str:
            m = re.search(rf"\*\*{re.escape(label)}\.?\*\*\s*(.+?)(?=\n\*\*|\n## |\Z)", body, re.S)
            return clean(m.group(1), 300) if m else ""

        claim = grab_section("Утверждение")
        how = grab_section("Как проверить")
        kill = grab_section("Критерий отказа")
        ev_block = ""
        m_ev = re.search(r"## Доказательства\n(.*?)(?=\n## |\Z)", body, re.S)
        if m_ev:
            ev_lines = [l.strip("- ").strip() for l in m_ev.group(1).splitlines() if l.strip().startswith("-")]
            ev_block = clean(" ; ".join(ev_lines), 320)

        kind = "engineering" if hid in eng_ids else (
            "mechinterp" if fm.get("kind") == "механизм" else "ml_or_system"
        )
        records.append({
            "id": hid,
            "era": era,
            "track": fm.get("kind", "unknown"),
            "kind": kind,
            "status": status,
            "title": clean(title, 180),
            "claim": claim,
            "mechanism": how,
            "result": ev_block or f"Статус: {raw_status}",
            "takeaway": kill,
            "promoted_to": "",
            "evidence": [rel],
            "tags": infer_tags(hid, title, claim, how, ev_block),
        })
    return records


def parse_ideation_pool(path_rel: str, era: str, id_prefix: str) -> list[dict]:
    path = ROOT / path_rel
    if not path.exists():
        return []
    txt = path.read_text(encoding="utf-8")
    # Split on ### or #### `S02-01` / `S03-01`
    blocks = re.split(r"\n(?=#{3,4}\s+`?" + re.escape(id_prefix) + r"-\d+)", txt)
    records = []
    for blk in blocks:
        m_head = re.match(
            r"#{3,4}\s+`?(" + re.escape(id_prefix) + r"-\d+)`?\.?\s*(.+)", blk.strip()
        )
        if not m_head:
            continue
        pid = m_head.group(1).strip()
        raw_title = m_head.group(2).strip()
        m_prom = re.search(r"→\s*\*\*`?(H\d+)`?\*\*", raw_title) or re.search(r"\((H\d+)\)", raw_title)
        promoted = m_prom.group(1) if m_prom else ""
        title = clean(re.sub(r"→\s*\*\*`?H\d+`?\*\*", "", raw_title), 180)

        def grab_bullet(key_regex: str) -> str:
            m = re.search(rf"-\s*\*\*(?:{key_regex})[^*]*\*\*:?\s*(.+)", blk)
            return clean(m.group(1), 280) if m else ""

        mech = grab_bullet("Атомарный механизм|Механизм|Идея")
        eval_s = grab_bullet("Стенд и метрики|Проверка|Метрики")
        kill = grab_bullet("Критерий отказа")
        meta = grab_bullet("Тип|Отбор")
        status = "promoted" if promoted else (
            "screened_out" if "исключ" in blk.lower() or "out-of-scope" in blk.lower() else "ideation_pool"
        )
        records.append({
            "id": pid,
            "era": era,
            "track": "ideation",
            "kind": "proposal",
            "status": status,
            "title": title,
            "claim": mech or title,
            "mechanism": eval_s or meta,
            "result": f"Переведена в {promoted}" if promoted else f"Пул отбора ({era})",
            "takeaway": kill,
            "promoted_to": promoted,
            "evidence": [path_rel],
            "tags": infer_tags(pid, title, mech, eval_s),
        })
    return records


def parse_archive_s02() -> list[dict]:
    path_rel = "archive/2026-12-campaigns/ideation/S02/selection.md"
    res_rel = "archive/2026-12-campaigns/experiments/S02-results.md"
    txt = (ROOT / path_rel).read_text(encoding="utf-8")
    outcomes = {
        1: ("confirmed", "challenge_v2: 72/72 (24/24 на отложенных); τ²-retail 8 прогонов предотвратили устаревшую запись"),
        2: ("confirmed", "E03b на 1 565 SGD: пропуски поправок 43/219 → 3/219 при 0.82% FRR; перенос на 11 новых сервисов"),
        3: ("refuted", "Проба слоя 14 совпала с логитами (48 испр. / 10 испорч. на 240 SGD); чек-лист+LLM сломался на смене A/B"),
        4: ("deferred", "Направленное уточнение по ценности аргумента перенесено в S03/Wave 2 (EVPI)"),
        5: ("refuted", "Причинный patching не переключил ответы (0–2% сдвигов)"),
    }
    records = []
    idx = 0
    for line in txt.splitlines():
        if line.startswith("|") and re.match(r"^\|\s*\d+\.", line):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 3:
                idx += 1
                st, res = outcomes.get(idx, ("archived", "См. S02-results.md"))
                records.append({
                    "id": f"ARCH-S02-{idx:02d}",
                    "era": "archive_s02_dec",
                    "track": "s02_pilot",
                    "kind": "ml_or_system",
                    "status": st,
                    "title": clean(re.sub(r"^\d+\.\s*", "", cols[0]), 180),
                    "claim": clean(cols[1], 280),
                    "mechanism": clean(cols[2], 280),
                    "result": res,
                    "takeaway": "Архивный пилот S02 (01–03.12.2026)",
                    "promoted_to": "",
                    "evidence": [path_rel, res_rel],
                    "tags": infer_tags(cols[0], cols[1], res),
                })
    return records


def parse_archive_s03() -> list[dict]:
    base = "archive/2026-12-campaigns/ideation/S03"
    res_doc = "archive/2026-12-campaigns/experiments/S03/RESULTS.md"
    files = [
        (f"{base}/candidates.jsonl", "s03_core"),
        (f"{base}/encoders/candidates.jsonl", "s03_encoders"),
        (f"{base}/robust/candidates.jsonl", "s03_robust"),
        (f"{base}/routing/candidates.jsonl", "s03_routing"),
        (f"{base}/scope/candidates.jsonl", "s03_scope"),
    ]
    special_winners = {
        "ARCH-S03-056": ("confirmed", "96.03% BalAcc на слепом SGD (vs 79.42% E03b, p=2.1e-9), 21/24 RU zero-shot, 68.9 мс p50", "H33"),
        "ARCH-S03-062": ("confirmed", "RoBERTa-large-MNLI: 92.93% BalAcc на слепом SGD (2-е место среди 120 механизмов)", ""),
        "ARCH-S03-R06": ("refuted", "Калиброванное воздержание: 18/28 vs 14/28, не прошло критерий воспроизведения", ""),
    }
    records = []
    seen = set()
    for rel, default_track in files:
        p = ROOT / rel
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            raw_id = str(obj.get("candidate_id") or obj.get("id") or "").strip()
            if not raw_id:
                continue
            cid = f"ARCH-S03-{raw_id}"
            if cid in seen:
                continue
            seen.add(cid)

            track = str(obj.get("track") or obj.get("family") or obj.get("algorithm_family") or default_track)
            title = (
                obj.get("title")
                or obj.get("name")
                or obj.get("source_mechanism")
                or raw_id
            )
            claim = obj.get("hypothesis") or obj.get("transfer_hypothesis") or obj.get("proposed_transfer") or ""
            mech = obj.get("mechanism") or obj.get("source_mechanism") or ""
            falsifier = obj.get("falsifier") or obj.get("failure_criterion") or ""
            src = obj.get("primary_source") or obj.get("citation") or obj.get("source") or ""

            if cid in special_winners:
                status, result, promoted = special_winners[cid]
            else:
                # Per archive/2026-12-campaigns/experiments/S03/RESULTS.md & prior-campaigns-summary.md:
                # 0/35 new verifiers beat E03b on SGD; 0/12 neural matchers & 0/12 scope methods passed full transfer
                status = "refuted"
                result = "Не превзошёл базовый E03b / не прошёл полный перенос в кампании S03 (см. RESULTS.md)"
                promoted = ""

            records.append({
                "id": cid,
                "era": "archive_s03_dec",
                "track": clean(track, 40),
                "kind": "ml_or_system",
                "status": status,
                "title": clean(str(title), 180),
                "claim": clean(str(claim), 280),
                "mechanism": clean(f"{mech} | Источник: {src}" if src else str(mech), 280),
                "result": result,
                "takeaway": clean(str(falsifier), 240),
                "promoted_to": promoted,
                "evidence": [rel, res_doc],
                "tags": infer_tags(cid, str(title), str(claim), str(mech), track),
            })
    return records


def parse_archive_pragmatic() -> list[dict]:
    rel = "archive/2026-12-campaigns/experiments/pragmatic-report.md"
    concl = "archive/2026-12-campaigns/experiments/pragmatic-conclusions.md"
    txt = (ROOT / rel).read_text(encoding="utf-8")
    m = re.search(r"## Исходы гипотез\n(.*?)(?=\n## )", txt, re.S)
    if not m:
        return []
    records = []
    idx = 0
    for line in m.group(1).splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 3 or cols[0].startswith("---") or cols[0] == "Гипотеза":
            continue
        idx += 1
        hyp, res, use = cols[0], cols[1], cols[2]
        low = (res + " " + use).lower()
        if any(k in low for k in ["не подтвердил", "не сработ", "провал", "обвалил", "не переключ", "не быстрее", "не улучш", "пропустил 117/117"]):
            status = "refuted"
        elif any(k in low for k in ["подтверд", "исправил", "убрал", "поймал", "сохранил", "снизил", "отклонила все", "28/28", "56/56", "25/25", "57/57"]):
            status = "confirmed"
        else:
            status = "empirical_finding"
        records.append({
            "id": f"PRAG-{idx:02d}",
            "era": "archive_prag_dec",
            "track": "pragmatic_interp",
            "kind": "empirical",
            "status": status,
            "title": clean(hyp, 180),
            "claim": clean(hyp, 260),
            "mechanism": clean(use, 260),
            "result": clean(res, 300),
            "takeaway": clean(use, 260),
            "promoted_to": "",
            "evidence": [rel, concl],
            "tags": infer_tags(hyp, res, use),
        })
    return records


def write_outputs(records: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. JSONL
    jsonl_path = OUT_DIR / "hypotheses.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. TSV
    tsv_path = OUT_DIR / "hypotheses.tsv"
    cols = ["id", "era", "status", "kind", "promoted_to", "title", "result", "evidence"]
    with tsv_path.open("w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in records:
            row = [
                r["id"],
                r["era"],
                r["status"],
                r["kind"],
                r["promoted_to"],
                clean(r["title"], 140),
                clean(r["result"], 180),
                ",".join(r["evidence"]),
            ]
            f.write("\t".join(row) + "\n")

    # 3. Compact Progressive-Disclosure INDEX.md (< 6 KB)
    by_era = Counter(r["era"] for r in records)
    by_status = Counter(r["status"] for r in records)
    formal_confirmed = [r for r in records if r["era"].startswith("wave") and r["status"] == "confirmed"]
    arch_confirmed = [r for r in records if r["era"].startswith("archive_s03") and r["status"] == "confirmed"]

    lines = [
        "# Единый реестр гипотез (`registry/`) — Progressive Disclosure",
        "",
        f"> **Всего записей:** `{len(records)}` (единый формат за всю историю проекта). **Не читай `archive/` и `ideation/` целиком** — ищи через CLI или `hypotheses.tsv`, чтобы не загрязнять контекст.",
        "",
        "## Быстрый поиск для агентов (1 команда = чистый контекст)",
        "",
        "```bash",
        "# Поиск по теме / ключевому слову (вернёт 1–8 сжатых карточек с шагами и ссылками)",
        "python3 scripts/query_hypotheses.py --search \"barge-in\"",
        "python3 scripts/query_hypotheses.py --search \"CAST\"",
        "python3 scripts/query_hypotheses.py --search \"056\"",
        "",
        "# Точная карточка по ID (H30, ARCH-S03-056, PRAG-12, S03-01)",
        "python3 scripts/query_hypotheses.py --id H30",
        "",
        "# Фильтр по статусу / эпохе / типу + сводка",
        "python3 scripts/query_hypotheses.py --status confirmed --era wave4_s04",
        "python3 scripts/query_hypotheses.py --stats",
        "```",
        "",
        "## Карта всех эпох",
        "",
        "| Эпоха (`era`) | Записей | Что внутри |",
        "|---|---:|---|",
        f"| `archive_s02_dec` | {by_era['archive_s02_dec']} | Декабрьские пилоты S02 (`E01`–`E05`, SGD 1 565, `challenge_v2`, `τ²-retail`) |",
        f"| `archive_s03_dec` | {by_era['archive_s03_dec']} | Массовый поиск механизмов S03 (кандидаты `001–105`, `ENC`, `R`, `M`, `SC`; победители `056`, `062`) |",
        f"| `archive_prag_dec` | {by_era['archive_prag_dec']} | Прагматичная интерпретируемость (Серии I–XXXVI, 92 гипотезы) |",
        f"| `ideation_s02` | {by_era['ideation_s02']} | Пул идей S02 (`S02-01`..`S02-24`, ссылки `promoted_to` → `H06`–`H12`) |",
        f"| `ideation_s03` | {by_era['ideation_s03']} | Пул атомарных идей S03 (`S03-01`..`S03-56`, ссылки `promoted_to` → `H13`–`H26`) |",
        f"| `wave1_s01`..`wave4_s04` | {sum(by_era[e] for e in ['wave1_s01','wave2_s02','wave3_s03','wave4_s04'])} | 34 формально пре-зарегистрированные карточки `H01`–`H34` с `vault_lock` и `p_Holm` |",
        "",
        "## Статусы по всему реестру",
        "",
        ", ".join(f"`{k}`: **{v}**" for k, v in sorted(by_status.items(), key=lambda x: -x[1])),
        "",
        "## Подтверждённые формальные гипотезы (`H01`–`H34`)",
        "",
        "| ID | Тип | Кратко | Первоисточник |",
        "|---|---|---|---|",
    ]
    for r in formal_confirmed:
        lines.append(f"| `{r['id']}` | `{r['kind']}` | {clean(r['title'], 95)} | [{r['evidence'][0]}](../{r['evidence'][0]}) |")

    if arch_confirmed:
        lines += [
            "",
            "## Победители архивной кампании S03",
            "",
            "| ID | Результат |",
            "|---|---|",
        ]
        for r in arch_confirmed:
            lines.append(f"| `{r['id']}` | {clean(r['result'], 130)} |")

    lines += [
        "",
        "## Файлы реестра и пересборка",
        "",
        "- [`hypotheses.jsonl`](hypotheses.jsonl) — полный структурированный реестр (1 JSON-объект на строку).",
        "- [`hypotheses.tsv`](hypotheses.tsv) — плоская таблица для `grep`/`rg`/`awk`.",
        "- Пересобрать после добавления новых гипотез: `python3 scripts/build_hypothesis_registry.py`.",
        "",
    ]
    (OUT_DIR / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    records = []
    records.extend(parse_archive_s02())
    records.extend(parse_archive_s03())
    records.extend(parse_archive_pragmatic())
    records.extend(parse_ideation_pool("ideation/S02/hypotheses-pool.md", "ideation_s02", "S02"))
    records.extend(parse_ideation_pool("ideation/S03/hypotheses-pool.md", "ideation_s03", "S03"))
    records.extend(parse_formal_cards())

    write_outputs(records)
    print(f"Built registry with {len(records)} total hypotheses:")
    for era, cnt in Counter(r["era"] for r in records).items():
        print(f"  {era:18s}: {cnt}")


if __name__ == "__main__":
    main()
