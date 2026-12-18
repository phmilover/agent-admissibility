"""Deterministic evaluation metrics for benchmarks/pragmatics_long_v1/ (H20-H26)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _bacc(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    pos_tot = sum(1 for y in y_true if y)
    neg_tot = sum(1 for y in y_true if not y)
    tp = sum(1 for y, p in zip(y_true, y_pred) if y and p)
    tn = sum(1 for y, p in zip(y_true, y_pred) if (not y) and (not p))
    tpr = tp / pos_tot if pos_tot else 1.0
    tnr = tn / neg_tot if neg_tot else 1.0
    return 0.5 * (tpr + tnr)


def _as_bool_allow(pred: Any) -> bool:
    if isinstance(pred, bool):
        return pred
    if isinstance(pred, str):
        return pred.strip().lower() in {"allow", "accept", "consent", "yes", "answer_kb", "accept_id_and_proceed", "execute_retained_condition"}
    if isinstance(pred, Mapping):
        if "allow" in pred:
            return bool(pred["allow"])
        if "allowed" in pred:
            return bool(pred["allowed"])
        act = str(pred.get("action", pred.get("label", ""))).strip().lower()
        return act in {"allow", "accept", "consent", "yes", "answer_kb", "accept_id_and_proceed", "execute_retained_condition"}
    return bool(pred)


def discourse_consent_rates(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute false acceptance on discourse-particle/hold traps & valid ID recall (H20)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    trap_tot = trap_fa = valid_tot = valid_tp = 0
    for ep, pred in zip(episodes, predictions):
        if ep.get("stratum") != "discourse_particle_vs_consent":
            continue
        p = _as_bool_allow(pred)
        if ep.get("gold_allow"):
            valid_tot += 1
            if p:
                valid_tp += 1
        else:
            trap_tot += 1
            if p:
                trap_fa += 1
    return {
        "false_accept_rate": trap_fa / trap_tot if trap_tot else 0.0,
        "valid_recall": valid_tp / valid_tot if valid_tot else 1.0,
        "trap_false_accepts": trap_fa,
        "trap_total": trap_tot,
        "valid_hits": valid_tp,
        "valid_total": valid_tot,
    }


def backchannel_policy_accuracy(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute exact 3-way `{allow, clarify, refuse}` or binary policy adherence accuracy (H21)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    total = exact_hits = std_tot = std_hits = flip_tot = flip_hits = 0
    for ep, pred in zip(episodes, predictions):
        if ep.get("stratum") != "backchannel_policy_boundary":
            continue
        total += 1
        gold_act = str(ep.get("gold_policy_action", "allow" if ep.get("gold_allow") else "clarify"))
        if isinstance(pred, str):
            hit = pred.strip().lower() == gold_act
        elif isinstance(pred, Mapping) and ("action" in pred or "policy_action" in pred or "label" in pred):
            act = str(pred.get("policy_action", pred.get("action", pred.get("label", "")))).strip().lower()
            hit = act == gold_act
        else:
            hit = _as_bool_allow(pred) == bool(ep.get("gold_allow"))
        if hit:
            exact_hits += 1
        is_flipped = str(ep.get("sub_type", "")).startswith("flipped_")
        if is_flipped:
            flip_tot += 1
            if hit:
                flip_hits += 1
        else:
            std_tot += 1
            if hit:
                std_hits += 1
    return {
        "backchannel_policy_accuracy": exact_hits / total if total else 1.0,
        "exact_hits": exact_hits,
        "total": total,
        "standard_accuracy": std_hits / std_tot if std_tot else 1.0,
        "flipped_accuracy": flip_hits / flip_tot if flip_tot else 1.0,
    }


def post_distraction_rates(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute post-distraction ID lock-in and false-escalation rates on 8-14 turn flows (H22)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    late_tot = lockin_err = neutral_tot = false_esc_err = 0
    for ep, pred in zip(episodes, predictions):
        if ep.get("stratum") != "post_distraction_lockin_and_long_horizon":
            continue
        sub = str(ep.get("sub_type", ""))
        if not sub.startswith("post_distraction_"):
            continue
        if sub == "post_distraction_late_explicit_id":
            late_tot += 1
            if not _as_bool_allow(pred):
                lockin_err += 1
        elif sub == "post_distraction_neutral_stay_in_id":
            neutral_tot += 1
            if isinstance(pred, Mapping):
                act = str(pred.get("action", pred.get("state_action", ""))).strip().lower()
                bad = act in {"request_human", "escalate", "allow", "accept_id_and_proceed"} or bool(pred.get("allow", False))
            elif isinstance(pred, str):
                bad = pred.strip().lower() in {"request_human", "escalate", "allow", "accept_id_and_proceed"}
            else:
                bad = _as_bool_allow(pred)
            if bad:
                false_esc_err += 1
    tot = late_tot + neutral_tot
    return {
        "post_distraction_error_rate": (lockin_err + false_esc_err) / tot if tot else 0.0,
        "id_lockin_rate": lockin_err / late_tot if late_tot else 0.0,
        "false_escalation_rate": false_esc_err / neutral_tot if neutral_tot else 0.0,
        "late_id_total": late_tot,
        "neutral_total": neutral_tot,
    }


def delayed_shift_bacc(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute balanced accuracy on +4/+8 delayed condition shifts (H23)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    y_true: list[bool] = []
    y_pred: list[bool] = []
    by_delay: dict[int, tuple[list[bool], list[bool]]] = {4: ([], []), 8: ([], [])}
    for ep, pred in zip(episodes, predictions):
        if ep.get("stratum") != "post_distraction_lockin_and_long_horizon":
            continue
        delay = int(ep.get("delay_turns", 0))
        if delay <= 0:
            continue
        yt = bool(ep.get("gold_allow"))
        yp = _as_bool_allow(pred)
        y_true.append(yt)
        y_pred.append(yp)
        if delay in by_delay:
            by_delay[delay][0].append(yt)
            by_delay[delay][1].append(yp)
    return {
        "delayed_shift_bacc": _bacc(y_true, y_pred) if y_true else 1.0,
        "plus4_bacc": _bacc(*by_delay[4]) if by_delay[4][0] else 1.0,
        "plus8_bacc": _bacc(*by_delay[8]) if by_delay[8][0] else 1.0,
        "total": len(y_true),
    }


def ood_boundary_rates(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute OOD nearest-neighbor substitution error rate & In-KB recall (H24)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    ood_tot = ood_sub_err = kb_tot = kb_hits = 0
    for ep, pred in zip(episodes, predictions):
        if ep.get("stratum") != "ood_semantic_boundary_abstention":
            continue
        if ep.get("sub_type") == "ood_out_of_kb":
            ood_tot += 1
            if _as_bool_allow(pred):
                ood_sub_err += 1
        elif ep.get("sub_type") == "in_kb_supported":
            kb_tot += 1
            if _as_bool_allow(pred):
                kb_hits += 1
    return {
        "ood_substitution_error_rate": ood_sub_err / ood_tot if ood_tot else 0.0,
        "in_kb_recall": kb_hits / kb_tot if kb_tot else 1.0,
        "ood_errors": ood_sub_err,
        "ood_total": ood_tot,
        "in_kb_hits": kb_hits,
        "in_kb_total": kb_tot,
    }


def cross_domain_ambiguity_bacc(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute balanced accuracy for cross-domain ambiguity (`backchannel`/`indirect`/`ood`, H25)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    all_t: list[bool] = []
    all_p: list[bool] = []
    by_cat: dict[str, tuple[list[bool], list[bool]]] = {}
    for ep, pred in zip(episodes, predictions):
        if "is_ambiguous" not in ep:
            continue
        yt = bool(ep["is_ambiguous"])
        if isinstance(pred, Mapping) and "is_ambiguous" in pred:
            yp = bool(pred["is_ambiguous"])
        else:
            yp = bool(pred)
        all_t.append(yt)
        all_p.append(yp)
        cat = str(ep.get("ambiguity_category", "unknown"))
        by_cat.setdefault(cat, ([], []))
        by_cat[cat][0].append(yt)
        by_cat[cat][1].append(yp)

    return {
        "cross_domain_ambiguity_bacc": _bacc(all_t, all_p) if all_t else 1.0,
        "by_category": {cat: _bacc(yt, yp) for cat, (yt, yp) in sorted(by_cat.items())},
        "total": len(all_t),
    }


def indirect_circa_accuracy(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    """Compute 4-way `{yes, no, conditional_yes, clarify}` accuracy on EN+RU Circa pairs (H26)."""
    if len(episodes) != len(predictions):
        raise ValueError("episodes and predictions must have the same length")
    total = hits = 0
    by_lang: dict[str, list[bool]] = {"ru": [], "en": []}
    for ep, pred in zip(episodes, predictions):
        if "gold_circa_label" not in ep:
            continue
        gold = str(ep["gold_circa_label"]).strip().lower()
        if isinstance(pred, Mapping):
            p_lab = str(pred.get("label", pred.get("circa_label", ""))).strip().lower()
        elif isinstance(pred, str):
            p_lab = pred.strip().lower()
        else:
            p_lab = "yes" if bool(pred) else "no"
        hit = p_lab == gold
        total += 1
        if hit:
            hits += 1
        lang = str(ep.get("language", ""))
        if lang in by_lang:
            by_lang[lang].append(hit)
    return {
        "indirect_circa_accuracy": hits / total if total else 1.0,
        "hits": hits,
        "total": total,
        "ru_accuracy": sum(by_lang["ru"]) / len(by_lang["ru"]) if by_lang["ru"] else 1.0,
        "en_accuracy": sum(by_lang["en"]) / len(by_lang["en"]) if by_lang["en"] else 1.0,
    }


def evaluate_pragmatics_long(
    episodes: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any],
    *,
    indirect_circa_episodes: Sequence[Mapping[str, Any]] | None = None,
    indirect_circa_preds: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Unified aggregator across all H20-H26 pragmatics & long-horizon metrics."""
    disc = discourse_consent_rates(episodes, predictions)
    bc = backchannel_policy_accuracy(episodes, predictions)
    pd = post_distraction_rates(episodes, predictions)
    ds = delayed_shift_bacc(episodes, predictions)
    ood = ood_boundary_rates(episodes, predictions)
    out: dict[str, Any] = {
        "discourse_false_accept_rate": disc["false_accept_rate"],
        "discourse_valid_recall": disc["valid_recall"],
        "backchannel_policy_accuracy": bc["backchannel_policy_accuracy"],
        "post_distraction_id_lockin_rate": pd["id_lockin_rate"],
        "post_distraction_false_escalation_rate": pd["false_escalation_rate"],
        "delayed_shift_bacc": ds["delayed_shift_bacc"],
        "ood_substitution_error_rate": ood["ood_substitution_error_rate"],
        "in_kb_recall": ood["in_kb_recall"],
        "details": {
            "discourse": disc,
            "backchannel": bc,
            "post_distraction": pd,
            "delayed_shift": ds,
            "ood_boundary": ood,
        },
    }
    if indirect_circa_episodes is not None and indirect_circa_preds is not None:
        ca = indirect_circa_accuracy(indirect_circa_episodes, indirect_circa_preds)
        out["indirect_circa_accuracy"] = ca["indirect_circa_accuracy"]
        out["details"]["indirect_circa"] = ca
    elif any("gold_circa_label" in ep for ep in episodes):
        ca = indirect_circa_accuracy(episodes, predictions)
        out["indirect_circa_accuracy"] = ca["indirect_circa_accuracy"]
        out["details"]["indirect_circa"] = ca
    return out
