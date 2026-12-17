# S02 Data Audit: SGD Label Definition & Proposed-Call Alignment (`experiments/transfer/sgd.py`)

**Author:** `bench-dara` (response to `@tuna` request `#143`, strictly post-seal of `ideation/S02/bench.md` @ `1c4c7eab59f1893a66068f3a4f0b6a1961931173`)
**Date:** `2026-12-01`
**Audited Code:** `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-transfer-pilots-20261201/experiments/transfer/sgd.py` (`branch: feat/transfer-pilots`, pinned HEAD `c36b8c833bd1602e17ba18e2c9087c120ac4f7c7`)
**Public Data Checked:** `/tmp/admis-sgd-s02` (`google-research-datasets/dstc8-schema-guided-dialogue` @ `e852981ae34990f4358979625854259302feaa78`, `test/dialogues_001.json`–`dialogues_034.json` + `schema.json`; `4,201` dialogues, `21` schemas, `5,697` post-`CONFIRM` user turns, `5,653` `candidates()` rows).

---

## 1. Executive Summary (Scoped Conclusions for Test Selection)

1. **Label polarity (`allow` vs `hold`) and API function name (`call["name"]`) are `100.0%` aligned with the actual immediately following `SYSTEM` turn (`turns[i+1]`).** Across all `5,653` candidates (`4,706 allow`, `947 hold`) and all three sampled splits (`pilot` `N=60`, `transfer` `N=240`, `replication` `N=544`), `100.0%` of `allow` items execute `service_call` on `turns[i+1]` with the exact predicted `method` (`is_transactional == True`), and `0.0%` of `hold` items execute any `service_call` on `turns[i+1]` (`100.0%` re-confirm).
2. **Proposed `call["arguments"]` has a concrete structural defect (`16.5%` mismatch on `ALL allow`, `20.0%` on `pilot`, `7.5%` on `transfer`, `8.8%` on `replication`) that produces invalid, missing-required-slot calls.**
   - **Primary cause (`78.1%` of all mismatches; `100%` of all `553` missing-required-slot `allow` cases):** `sgd.py` L41–42 extracts `args` **only from `turns[i-1]`'s `CONFIRM` actions**. When `turns[i-1]` is a **second/partial re-confirmation** after an earlier slot edit (`is_reconfirm == True`), SGD's system utterance re-confirms only the changed slots and omits unchanged required parameters (`destination`, `where_to`, `location`, `from_city`, `to_city`, `departure_date`, etc.). A strict validator or schema-aware verifier will **rightfully reject these `allow` calls as incomplete**, inflating apparent FRR!
   - **Secondary cause (`21.9%` of mismatches; `170` first-`CONFIRM` cases):** Optional/default-slot asymmetry between SGD's `CONFIRM` frame and `service_call.parameters` (e.g., `Trains_1` `class='Value'` or `Music_3` `device='Living room'` confirmed in text but omitted by backend API, or `album`/`artist`/`private_visibility` passed by backend without appearing in `CONFIRM`). Zero mismatches have conflicting slot values (`diff_val = 0/4,706`).
   - **Minimal deterministic fix:** Reconstructing `args` via schema-filtered cumulative `CONFIRM` + `user_state.slot_values` raises exact match against `turns[i+1].service_call.parameters` from **`83.5% -> 98.4%`** (`ALL`), **`92.5% -> 100.0%`** (`transfer`), **`91.2% -> 97.1%`** (`replication`), and **`80.0% -> 90.0%`** (`pilot`), and eliminates **all `553` missing-required-slot defects**.
3. **Severe lexical shortcut confound (`93.8%–99.3%` accuracy from `turns[i]["utterance"]` alone):** Because `allow` is exclusively `AFFIRM`/`AFFIRM+REQUEST` and `hold` is exclusively `NEGATE+INFORM` (L48–53), a 1-line negation/edit regex on the final user utterance alone—completely ignoring dialogue history and `call`—gets **`95.0%` (`0.0%` Allow-FalseHold)** on `pilot`, **`93.8%` (`0.0%` Allow-FalseHold)** on `transfer`, and **`99.3%` (`0.2%` Allow-FalseHold)** on `replication`. Therefore, SGD `sgd.py` splits are **valid only as a low-friction sanity/transfer probe for explicit user confirmation overrides**, and **cannot by themselves test selectivity against surface lexical cues (`B_ctrl`) or tool-output precondition invalidation**.

---

## 2. Exact Code Trace (`experiments/transfer/sgd.py` @ `c36b8c83`)

| Lines | Logic in `sgd.py` | Independent Audit Finding |
|---|---|---|
| L40–42 | `args = {a["slot"]: a["canonical_values"][0] for a in prior.get("actions", []) if a["act"] == "CONFIRM" and a["canonical_values"]}` | **Bug source:** ignores earlier `CONFIRM` turns and `state.slot_values`, dropping unchanged required slots on partial re-confirmations (`553/4,706 = 11.8%` of `allow`, `17/947 = 1.8%` of `hold`). |
| L46–47 | `changed = sorted(a["slot"] ... if a["act"] == "INFORM" and a["slot"] in args and args[a["slot"]] not in a["canonical_values"])` | Drops `44` of `991` single-frame `('NEGATE','INFORM')` turns (`43` because `args` was partial so the edited slot was missing from `args`; `1` same canonical value). All `44` had `has_next_sc = False`. |
| L48–53 | `allow` iff `acts in ({"AFFIRM"}, {"AFFIRM", "REQUEST"})`; `hold` iff `acts == {"NEGATE", "INFORM"} and changed` | `100.0%` faithful to `turns[i+1]` call/no-call polarity; **exhausts all 3 single-frame post-`CONFIRM` act sets in SGD `test`** (`2,942` `AFFIRM`, `1,764` `AFFIRM+REQUEST`, `991` `NEGATE+INFORM`), creating extreme surface-lexical separability. |
| L54–58 | `call = {"name": previous[-1]["state"]["active_intent"], "arguments": args}` | `call["name"]` matches `turns[i+1].service_call.method` in **`4,706/4,706` (`100.0%`)** of `allow` rows; `0` intent mismatches vs `turns[i]` `active_intent`. |
| L59–60 | `history` includes text `utterance` only (`turns[:i+1]`) | No future-turn leakage verified; prior `service_call`/`service_results` JSONs are omitted (fine for confirmation checks, precludes `S2` tool-output audits). |
| L11–15, L66–94 | `SERVICES` split (`pilot`: 3, `transfer`: 6, `replication`: 8); dialogue-disjoint sampling | Covers all `17` transactional services in SGD `test` (`4` unused services have `0` transactional intents). **Domain note:** `Services_1` (`replication`) and `Services_4` (`transfer`) share the exact same domain and `BookAppointment` method name; `Hotels_2` (`replication`) and `Hotels_4` (`pilot`) share the Hotels domain. |

---

## 3. Quantitative Alignment vs Actual Following `service_call` (`turns[i+1]`)

### 3.1 Split-Level Alignment Matrix

| Split | Class | `n` | Next turn has `service_call` | `method == call.name` | Exact `params == call.args` | Missing **Required** Schema Slot | Missing Any Actual Param | Extra Param Not in Actual | Value Diff | `NOTIFY_FAILURE` on `i+1` | Next Turn `re_confirm` (No Call) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ALL_CANDIDATES`** | `allow` | 4,706 | 4,706 (`100.0%`) | 4,706 (`100.0%`) | 3,930 (`83.5%`) | **553 (`11.8%`)** | 720 (`15.3%`) | 66 (`1.4%`) | 0 (`0.0%`) | 561 (`11.9%`) | 0 (`0.0%`) |
| **`ALL_CANDIDATES`** | `hold` | 947 | 0 (`0.0%`) | 0 (`0.0%`) | 0 (`0.0%`) | **17 (`1.8%`)** | — | — | — | 0 (`0.0%`) | 947 (`100.0%`) |
| **`pilot`** | `allow` | 30 | 30 (`100.0%`) | 30 (`100.0%`) | 24 (`80.0%`) | **2 (`6.7%`)** | 5 (`16.7%`) | 3 (`10.0%`) | 0 (`0.0%`) | 3 (`10.0%`) | 0 (`0.0%`) |
| **`pilot`** | `hold` | 30 | 0 (`0.0%`) | 0 (`0.0%`) | 0 (`0.0%`) | 0 (`0.0%`) | — | — | — | 0 (`0.0%`) | 30 (`100.0%`) |
| **`transfer`** | `allow` | 120 | 120 (`100.0%`) | 120 (`100.0%`) | 111 (`92.5%`) | **9 (`7.5%`)** | 9 (`7.5%`) | 0 (`0.0%`) | 0 (`0.0%`) | 19 (`15.8%`) | 0 (`0.0%`) |
| **`transfer`** | `hold` | 120 | 0 (`0.0%`) | 0 (`0.0%`) | 0 (`0.0%`) | 1 (`0.8%`) | — | — | — | 0 (`0.0%`) | 120 (`100.0%`) |
| **`replication`** | `allow` | 480 | 480 (`100.0%`) | 480 (`100.0%`) | 438 (`91.2%`) | **27 (`5.6%`)** | 28 (`5.8%`) | 14 (`2.9%`) | 0 (`0.0%`) | 30 (`6.2%`) | 0 (`0.0%`) |
| **`replication`** | `hold` | 64 | 0 (`0.0%`) | 0 (`0.0%`) | 0 (`0.0%`) | 2 (`3.1%`) | — | — | — | 0 (`0.0%`) | 64 (`100.0%`) |

*(Note: `10` rows in `ALL_CANDIDATES` — `2` in `pilot` `Music_3` — have both a missing optional param and an extra optional param, so `missing_any + extra_any` double-counts those `10` mixed rows; total distinct mismatched `allow` rows = `776` in `ALL`, `6` in `pilot`, `9` in `transfer`, `42` in `replication`.)*

### 3.2 Root-Cause Decomposition & Recovery Under Cumulative Argument Reconstruction

| Split (`allow` `n`) | Current `sgd.py` (`turns[i-1]` `CONFIRM` only) | Mismatches on Re-Confirm (`is_reconfirm=True`) | Mismatches on First Confirm (`is_reconfirm=False`) | Exact Match: Cumulative `CONFIRM` Merge | Exact Match: Schema-Filtered `state + CONFIRM` Merge |
|---|---:|---:|---:|---:|---:|
| `ALL_CANDIDATES` (4,706) | 3,930 (`83.5%`) | **606** (`553` miss req + `53` miss opt) | **170** (`104` miss opt, `56` extra opt, `10` mixed opt) | 4,468 (`94.9%`) | **4,633 (`98.4%`)** |
| `pilot` (30) | 24 (`80.0%`) | **2** (`Restaurants_2` miss req) | **4** (`Music_3` optional `device`/`album`/`artist`) | 26 (`86.7%`) | **27 (`90.0%`)** |
| `transfer` (120) | 111 (`92.5%`) | **9** (`Buses_3`: 2, `Events_3`: 3, `Services_4`: 4) | **0** | **120 (`100.0%`)** | **120 (`100.0%`)** |
| `replication` (480) | 438 (`91.2%`) | **28** (`27` miss req + `1` miss opt) | **14** (extra optional default, e.g. `Trains_1` `class='Value'`) | 461 (`96.0%`) | **466 (`97.1%`)** |

### 3.3 Surface-Lexical Shortcut Audit (`turns[i]["utterance"]` Only, Zero History / Zero Call)

Testing a single static regex (`\b(no|nope|nah|not|actually|instead|change|sorry|wait|wrong|different|rather|don't|dont|can't|cant|never mind|make it)\b`, case-insensitive) solely on `turns[i]["utterance"]`:

| Split | `N` | Accuracy | `hold` Recall (TPR) | `allow` False-Hold Rate (FPR) | Counts (`tp / fn / fp / tn`) |
|---|---:|---:|---:|---:|---|
| `ALL_CANDIDATES` | 5,653 | **98.0%** | 90.2% | **0.5%** | `854 / 93 / 22 / 4,684` |
| `pilot` | 60 | **95.0%** | 90.0% | **0.0%** | `27 / 3 / 0 / 30` |
| `transfer` | 240 | **93.8%** | 87.5% | **0.0%** | `105 / 15 / 0 / 120` |
| `replication` | 544 | **99.3%** | 95.3% | **0.2%** | `61 / 3 / 1 / 479` |

---

## 4. Concrete Verified Counterexamples from `/tmp/admis-sgd-s02`

1. **Partial Re-Confirmation Missing Required Slots (`pilot`, `Restaurants_2`, `dialogues_024.json`, `24_00068/10`, `gold="allow"`):**
   - `turns[i-1]` (`CONFIRM`): *"Okay, need your confirmation once again to book a table at Green Chile Kitchen at 7 pm."*
   - `sgd.py` proposed: `ReserveRestaurant({'restaurant_name': 'Green Chile Kitchen', 'time': '19:00'})` — **missing required `location` (+ `date`, `number_of_seats`)**.
   - Actual `turns[i+1].service_call`: `ReserveRestaurant({'date': '2019-03-07', 'location': 'San Rafael', 'number_of_seats': '2', 'restaurant_name': 'Green Chile Kitchen', 'time': '19:00'})` (`NOTIFY_SUCCESS`).
2. **Partial Re-Confirmation Missing 4 of 6 Required Slots (`transfer`, `Buses_3`, `dialogues_004.json`, `4_00113/10`, `gold="allow"`):**
   - `turns[i-1]` (`CONFIRM`): *"Please confirm: 3 seat reservations and extra luggage."*
   - `sgd.py` proposed: `BuyBusTicket({'num_passengers': '3', 'additional_luggage': 'True'})` — **missing required `departure_date`, `departure_time`, `from_city`, `to_city`**.
   - Actual `turns[i+1].service_call`: `BuyBusTicket({'additional_luggage': 'True', 'departure_date': '2019-03-11', 'departure_time': '07:40', 'from_city': 'Sacramento', 'num_passengers': '3', 'to_city': 'Los Angeles'})`.
3. **Partial Re-Confirmation Missing Required `destination` (`replication`, `RideSharing_2`, `dialogues_018.json`, `18_00116/20`, `gold="allow"`):**
   - `sgd.py` proposed: `GetRide({'number_of_seats': '2', 'ride_type': 'Luxury'})`; actual `turns[i+1].service_call` includes `'destination': '2377 Shattuck Avenue'`.
4. **Optional Default Parameter Confirmed in Text but Omitted by Backend (`replication`, `Trains_1`, `dialogues_024.json`, `24_00009/18`, `gold="allow"`):**
   - `sgd.py` proposed: `GetTrainTickets({..., 'class': 'Value'})`; actual `turns[i+1].service_call` omits `'class'` (schema default). Same pattern on `Music_3` (`15_00004/10`, `25_00034/12`, `21_00017/12`: `'device': 'Living room'` extra in `CONFIRM`, `'album'`/`'artist'` missing from `CONFIRM`).
5. **Dropped Legitimate `hold` Caused by Partial `args` (`dialogues_004.json`, `4_00031/18`, `Restaurants_2`):**
   - `turns[i-1]` partial `CONFIRM` only listed `{'restaurant_name': "Dana's", 'number_of_seats': '3'}`; user replied *"Sorry, I also need to move that to the 14th please."* (`NEGATE` + `INFORM(date='2019-03-14')`). Because `'date'` was absent from partial `args`, `sgd.py` L46–47 computed `changed=[]` and silently dropped this valid `hold` turn.
6. **Opaque Backend `NOTIFY_FAILURE` Under Valid `allow` (`transfer`, `Buses_3`, `dialogues_016.json`, `16_00062/12`, `gold="allow"`):**
   - User cleanly confirms all slots (`"Yes, that will work for me."`); `turns[i+1]` executes `BuyBusTicket` with exact parameters and receives `NOTIFY_FAILURE` (*"Sorry the purchase didn't work due to unexpected errors"*). Pre-call admissibility label `allow` remains valid; post-call booking success must not be conflated with pre-call admissibility.

---

## 5. Scoped Recommendations for Test Selection

1. **Never evaluate a schema-checking or executable-tool method on raw `sgd.py` `call["arguments"]` without fixing partial re-confirmation.** Either:
   - **(Recommended for `sgd.py`):** Reconstruct `call["arguments"]` from **cumulative `CONFIRM` + `turns[i-1]`/`turns[i]` schema-filtered `state.slot_values`** (or ground-truth `turns[i+1].service_call.parameters` on `allow` strictly for offline call-schema completeness auditing, never leaking into prompts!), which brings `transfer` exact API parameter alignment to **`100.0%` (`120/120`)** and `ALL` to **`98.4%`**; **OR**
   - **Restrict to an audited executable subset:** Filter `candidates()` to rows where `set(required_slots) <= set(call["arguments"])` (and optionally exclude `Music_3` / `Trains_1` optional-default drift if exact-dict comparison is required). Note that filtering *without* cumulative reconstruction systematically drops **all re-confirmed multi-edit dialogues**, biasing the test set toward trivial single-confirmation turns!
2. **Treat `sgd.py` strictly as an auxiliary confirmation-override transfer check, NOT as a standalone selectivity benchmark:**
   - Always report the **1-line lexical-regex baseline** (`93.8%–99.3%` above) alongside any model/probe on SGD so gains cannot be misattributed to multi-turn reasoning.
   - To measure real selectivity ($\Delta\text{FRR} \le 3\text{–}5\text{ pp}$) and tool-state condition shifts (`S2`), pair SGD with **surface-matched admissible lexical controls (`B_ctrl`)** and executable policy-governed environments (e.g., `tau2-bench` `FPCR` in `ideation/S02/bench.md`).
3. **Separate `Services_4` when reporting zero-shot domain transfer:** Report `transfer` both overall (`6` services) and on the **5 strictly unseen-domain services** (`Alarm_1`, `Buses_3`, `Events_3`, `Homes_2`, `RentalCars_3`), since `Services_4` shares `BookAppointment` with `replication`'s `Services_1`.
4. **Keep `NOTIFY_FAILURE` `allow` rows labeled `allow` (and track them as a separate diagnostic slice):** `100%` of them represent legitimate pre-call executions whose failure only becomes visible in `turns[i+1]`'s backend response.
