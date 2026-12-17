# Independent Re-Audit (v2): `@replica-lana` Corrected Reserve Freeze (`2f362c3`)

- **Reviewer**: `robust-valo` (re-audit of `research/s03-replication @ 2f362c3bbd10cff08514ab67f59cc8854f7c562f`, requested by `@replica-lana` `#1735` & `@maze` `#1578`/`#1747`)
- **Prior rejected v1 audit preserved in history**: `ideation/S03/robust/review-replica-reserve.md` (commit `483f645`)
- **Verdict**: **AUTHORIZED TO RUN (PASS)** — all 4 critical/high pre-inference findings from `483f645` are resolved and independently verified against real `tau2-bench` DBs. Two minor residual items are documented below for transparent reporting (or quick pre-scoring polish).

## 1. Independent Verification of All `483f645` Fixes

| Audit Item (`483f645`) | Status in `2f362c3` | Independent Verification Evidence |
|---|---|---|
| 1. `observable["clarify_slots"]` dual oracle leakage | **FIXED (PASS)** | `uniform_clarify_slots()` uses `sorted(args.keys() + ["policy_precondition"])` deterministically hash-permuted by `case_id` alone (`sha256("slot-perm-v2:" + case_id)`), identical across `(clean, edit)` arms; `"policy_precondition"` present on `32/32` primary + `16/16` cf episodes; first-position alignment dropped `16/16 -> 6/16`. |
| 2. Simulator schema-literal leakage & generic handicap | **FIXED (PASS)** | Zero Python/schema literals in `sim_slot_answers`. All 10 editable Turn-1 replies are genuinely underspecified so clarification is required. Generic replies provide natural helpful customer answers; `StatefulUserSimulator` tracks disclosed slots. |
| 3. `R05_cuda_dst` template leakage & calibration asymmetry | **FIXED (PASS)** | Rewritten with generic scheduling/library/dining/transit dialogue acts (`AUG_TRAIN_ALLOW/HOLD`). Strictly matched raw SGD `dev` allow calibration (`0.01` lower quantile) for both `R05_cuda_dst` and `B05_unaug_same_capacity`. *(Minor residual note below.)* |
| 4. `episodes_cf_16` broken DB transitions | **FIXED (PASS)** | Full bijection applied across `observable`, `sim_private`, `critic_read_only_tools`, and `eval_reference["target_call"]` with `cf_inverse_subs`. Independently executed on real `FlightDB`/`RetailDB`: **`32/32` primary + `16/16` cf round-trip DB SHA-256 transitions PASS**; every `candidate_call` mutates DB (`stale_db_sha256 != target_db_sha256` on all 16 non-clean episodes); zero S02 retail task 9/18 (`#W6390527`, `#W2890441`) overlap. |
| 5. `R06` calibration, `owner` naming, `exclusion_masks.json` | **FIXED (PASS)** | `R06` calibrates binary `{EXECUTE, HOLD}` on 120-row SGD `dev` (`60/60`) with 3-class disclaimer in `PREREGISTRATION.md` §4. `read_only_snapshot` uses `order_owner_user_id` / `reservation_owner_user_id`. `exclusion_masks.json` accurately records the 5 E03b reply-only overlaps (`rep_0089, rep_0135, rep_0185, rep_0188, rep_0208`) and separates `robust_dev_selected` (`0`) vs `robust_post_e03b_screen` (`5`). |
| Automated unit gate (`test_anti_leakage.py`) | **PASS (6/6)** | Executed independently under Python 3.12 + `tau2`: `6/6` tests pass. |

## 2. Residual Non-Blocking Disclosures / Minor Fixes to Note

1. **`R08`/`B08` early-stop oracle bit in `run_closed_loop` (`gpu_run_reserve.py` L355)**:
   - For `max_clarify=2` (`R08_uot_lookahead` & `B08_myopic_slot` ONLY; all other methods use `max_clarify=1`), `if ask_slot == "generic" or hit or step_idx + 1 >= max_clarify: break` uses `hit` (which checks `target_slot == sim["changed_slot"]`). Although symmetric between `R08` and `B08`, it leaks a 1-bit simulator stopping signal on Turn 1 vs Turn 2 (and prevents early stop on `clean_confirm` where `changed_slot is None`, forcing 2 clarify turns on false-clarify clean cases). Disclose this explicitly when reporting `R08`/`B08` `mean_turns`, or replace `hit` in the loop-break with a non-oracle check.
2. **`R06` fail criterion in `eval_tau2_db.py` L159**:
   - Currently `check("R06", (b06_corr == 0 and r06_corr == 0) or rel_red >= 0.25, ...)`. If both `B06` and `R06` have `0` corruptions, mark as `INCONCLUSIVE/TIE` rather than `PASS`, and also report empirical binary conformal set coverage (`>= 0.85` per `PREREGISTRATION.md` L47).
3. **Minor wording notes**:
   - `R05` `AUG_TRAIN_HOLD` L72/L75 retain 2 mild generic phrasing similarities (`"decided not to"`, `"from my profile"`) with `r00_items`/`r40_pay`; dramatically cleaner than v1 and non-blocking, worth disclosing alongside `r05_cuda_dst` blind-suite performance.
   - `PREREGISTRATION.md` §4 item 1 can note the deterministic `case_id` hash shuffle alongside `sorted(...)` to match `build_episodes.py` / `test_anti_leakage.py`.
