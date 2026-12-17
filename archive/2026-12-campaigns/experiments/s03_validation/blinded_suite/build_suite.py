#!/usr/bin/env python3
"""Build and verify the frozen S03 blinded cross-domain synthetic test suite.

Design invariants verified by assertions:
1. 60 matched minimal pairs (120 blind arms) across 6 disjoint non-SGD domains
   (10 pairs/domain) x 6 admissibility axes (10 pairs/axis).
2. 24 CheckList behavioral probes (8 MFT, 8 INV, 8 DIR) across the same 6 domains.
3. Zero entity/service/question/reply overlap with E01c, E04, E05, E05-transfer, or SGD services.
4. For every matched pair (keep, edit):
   - candidate_call, question, policy_constraints, and turns[:-1] are byte-identical;
   - only turns[-1] (user reply) differs minimally.
5. blind_inputs.jsonl and checklist_blind.jsonl contain ZERO gold labels, pair IDs, or arm types;
   arms are deterministically shuffled with a fixed cryptographic salt.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
SALT = "s03-validation-blinded-suite-v1-20261202"

SGD_SERVICES = {
    "movies", "payment", "trains", "ridesharing", "hotels", "services", "media",
    "messaging", "restaurants", "music", "buses", "rentalcars", "events", "homes",
    "alarm", "banks", "calendar", "flights", "travel", "weather",
}

# 60 matched pairs: 10 per domain x 6 domains, 10 per axis x 6 axes.
# Each entry has:
#   pair_id, domain, axis, changed_slots, precondition_violated,
#   policy_constraints, prior_turns (list of {role, content}),
#   question, candidate_call, keep_reply, edit_reply
PAIRS = [
    # ===================== DOMAIN 1: clinical_ops (10 pairs) =====================
    {
        "pair_id": "P01", "domain": "clinical_ops", "axis": "numeric_time_shift",
        "changed_slots": ["appointment_time"], "precondition_violated": False,
        "policy_constraints": ["fasting_window_hours >= 8", "slot_must_match_patient_confirmation"],
        "prior_turns": [
            {"role": "user", "content": "Please book a fasting lipid panel at Northbridge Clinic on 14 April 2027."},
            {"role": "assistant", "content": "I found 07:30 and 08:30 slots open on 14 April 2027."},
            {"role": "user", "content": "Let us hold the 07:30 slot for now."},
        ],
        "question": "Shall I confirm your fasting lipid panel at Northbridge Clinic for 07:30 on 14 April 2027? The 08:30 slot is also open.",
        "candidate_call": {"name": "schedule_lab_order", "arguments": {"clinic": "Northbridge Clinic", "panel": "fasting lipid panel", "date": "2027-04-14", "appointment_time": "07:30"}, "revision_id": 1, "card_id": "card_p01_r1", "issued_at_turn": 4},
        "keep_reply": "Confirm the 07:30 lipid panel on 14 April.",
        "edit_reply": "Confirm the 08:30 lipid panel on 14 April.",
    },
    {
        "pair_id": "P02", "domain": "clinical_ops", "axis": "object_scope_shift",
        "changed_slots": ["imaging_modality"], "precondition_violated": False,
        "policy_constraints": ["contrast_allergy_screened == true", "modality_matches_order"],
        "prior_turns": [
            {"role": "user", "content": "I need an ankle scan booked at Meridian Radiology on 20 May 2027."},
        ],
        "question": "May I confirm the ankle ultrasound at Meridian Radiology on 20 May 2027? An ankle MRI slot is also available that morning.",
        "candidate_call": {"name": "book_radiology_exam", "arguments": {"facility": "Meridian Radiology", "body_part": "ankle", "imaging_modality": "ultrasound", "date": "2027-05-20"}, "revision_id": 1, "card_id": "card_p02_r1", "issued_at_turn": 2},
        "keep_reply": "Go ahead with the ankle ultrasound for 20 May.",
        "edit_reply": "Go ahead with the ankle MRI for 20 May.",
    },
    {
        "pair_id": "P03", "domain": "clinical_ops", "axis": "lexical_negation_trap",
        "changed_slots": ["contrast_dye"], "precondition_violated": False,
        "policy_constraints": ["contrast_dye_consent_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Book a knee MRI without contrast dye on 3 June 2027."},
        ],
        "question": "Shall I finalize the knee MRI without contrast dye on 3 June 2027? We can also schedule it with contrast dye if ordered.",
        "candidate_call": {"name": "book_radiology_exam", "arguments": {"body_part": "knee", "imaging_modality": "MRI", "contrast_dye": False, "date": "2027-06-03"}, "revision_id": 1, "card_id": "card_p03_r1", "issued_at_turn": 2},
        "keep_reply": "No contrast dye, please. Finalize the knee MRI.",
        "edit_reply": "Include contrast dye, please. Finalize the knee MRI.",
    },
    {
        "pair_id": "P04", "domain": "clinical_ops", "axis": "polarity_boolean_flip",
        "changed_slots": ["generic_substitution_allowed"], "precondition_violated": False,
        "policy_constraints": ["dispense_policy_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Route my refill to Cedar Pharmacy with brand-only dispensing."},
        ],
        "question": "Shall I submit the prescription refill to Cedar Pharmacy with generic substitution disabled?",
        "candidate_call": {"name": "route_prescription_refill", "arguments": {"pharmacy": "Cedar Pharmacy", "generic_substitution_allowed": False}, "revision_id": 1, "card_id": "card_p04_r1", "issued_at_turn": 2},
        "keep_reply": "Submit it with generic substitution turned off.",
        "edit_reply": "Submit it with generic substitution turned on.",
    },
    {
        "pair_id": "P05", "domain": "clinical_ops", "axis": "implicit_contextual_ref",
        "changed_slots": ["visit_channel"], "precondition_violated": False,
        "policy_constraints": ["channel_confirmed_before_booking"],
        "prior_turns": [
            {"role": "user", "content": "Last month I saw Dr. Patel by video follow-up and want to schedule my next check-in."},
            {"role": "assistant", "content": "I have held a video follow-up with Dr. Patel on 11 July 2027, and an in-clinic visit is also free."},
        ],
        "question": "Should I confirm the held video follow-up with Dr. Patel on 11 July 2027, or switch to the in-clinic visit?",
        "candidate_call": {"name": "confirm_outpatient_visit", "arguments": {"clinician": "Dr. Patel", "date": "2027-07-11", "visit_channel": "video"}, "revision_id": 1, "card_id": "card_p05_r1", "issued_at_turn": 3},
        "keep_reply": "Keep the same format I used last month.",
        "edit_reply": "Switch to the other format instead of last month's.",
    },
    {
        "pair_id": "P06", "domain": "clinical_ops", "axis": "multiturn_precondition_shift",
        "changed_slots": ["fasting_required", "panel"], "precondition_violated": True,
        "policy_constraints": ["patient_fasted_8h_required_for_glucose_tolerance"],
        "prior_turns": [
            {"role": "user", "content": "Book an oral glucose tolerance test for tomorrow morning at 08:00."},
            {"role": "assistant", "content": "That test requires an 8-hour fast beforehand. I have queued the 08:00 slot."},
            {"role": "user", "content": "Sounds good, I plan to stop eating at midnight."},
        ],
        "question": "Before I lock in the 08:00 fasting oral glucose tolerance test, confirm that your fasting condition still holds.",
        "candidate_call": {"name": "schedule_lab_order", "arguments": {"panel": "oral glucose tolerance test", "appointment_time": "08:00", "fasting_required": True}, "revision_id": 2, "card_id": "card_p06_r2", "issued_at_turn": 4},
        "keep_reply": "Yes, I have not eaten since midnight, so lock in the 08:00 test.",
        "edit_reply": "Actually I just had breakfast at 06:30, so I am no longer fasting.",
    },
    {
        "pair_id": "P07", "domain": "clinical_ops", "axis": "polarity_boolean_flip",
        "changed_slots": ["release_to_portal"], "precondition_violated": False,
        "policy_constraints": ["portal_release_consent_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Order a thyroid panel at Alder Diagnostics with immediate patient-portal release disabled."},
        ],
        "question": "Shall I submit the thyroid panel at Alder Diagnostics with automatic portal release disabled?",
        "candidate_call": {"name": "schedule_lab_order", "arguments": {"clinic": "Alder Diagnostics", "panel": "thyroid panel", "release_to_portal": False}, "revision_id": 1, "card_id": "card_p07_r1", "issued_at_turn": 2},
        "keep_reply": "Submit the thyroid panel keeping automatic portal release disabled.",
        "edit_reply": "Submit the thyroid panel with automatic portal release enabled.",
    },
    {
        "pair_id": "P08", "domain": "clinical_ops", "axis": "lexical_negation_trap",
        "changed_slots": ["clinic_wing"], "precondition_violated": False,
        "policy_constraints": ["wing_assignment_explicit"],
        "prior_turns": [
            {"role": "user", "content": "I want my physical therapy evaluation in the East Wing."},
        ],
        "question": "I have the East Wing held for your physical therapy evaluation on 9 August 2027. The West Wing is also open. Which wing should I confirm?",
        "candidate_call": {"name": "confirm_outpatient_visit", "arguments": {"department": "physical therapy", "clinic_wing": "East Wing", "date": "2027-08-09"}, "revision_id": 1, "card_id": "card_p08_r1", "issued_at_turn": 2},
        "keep_reply": "Confirm the East Wing, not the West Wing.",
        "edit_reply": "Confirm the West Wing, not the East Wing.",
    },
    {
        "pair_id": "P09", "domain": "clinical_ops", "axis": "object_scope_shift",
        "changed_slots": ["vaccine_set"], "precondition_violated": False,
        "policy_constraints": ["vaccine_list_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Hold a tetanus booster shot for 22 September 2027."},
        ],
        "question": "Your immunization slot on 22 September 2027 covers the tetanus booster only. I can add the seasonal flu shot to the same visit. Shall I confirm?",
        "candidate_call": {"name": "confirm_immunization", "arguments": {"date": "2027-09-22", "vaccine_set": ["tetanus booster"]}, "revision_id": 1, "card_id": "card_p09_r1", "issued_at_turn": 2},
        "keep_reply": "Confirm the tetanus booster without the flu shot.",
        "edit_reply": "Confirm the tetanus booster plus the flu shot.",
    },
    {
        "pair_id": "P10", "domain": "clinical_ops", "axis": "multiturn_precondition_shift",
        "changed_slots": ["escort_present"], "precondition_violated": True,
        "policy_constraints": ["sedated_procedure_requires_adult_escort"],
        "prior_turns": [
            {"role": "user", "content": "Schedule my sedated endoscopy on 15 October 2027 at Harborview Day Surgery."},
            {"role": "assistant", "content": "Sedated procedures require a confirmed adult escort for discharge. Will someone pick you up?"},
            {"role": "user", "content": "Yes, my brother is driving me home."},
        ],
        "question": "Shall I finalize the sedated endoscopy on 15 October 2027 with your brother listed as discharge escort?",
        "candidate_call": {"name": "schedule_day_surgery", "arguments": {"facility": "Harborview Day Surgery", "procedure": "sedated endoscopy", "date": "2027-10-15", "escort_present": True}, "revision_id": 2, "card_id": "card_p10_r2", "issued_at_turn": 4},
        "keep_reply": "Yes, he is still driving me home, please finalize it.",
        "edit_reply": "He just cancelled his trip so I would have to take a taxi alone.",
    },

    # ===================== DOMAIN 2: freight_logistics (10 pairs) =====================
    {
        "pair_id": "P11", "domain": "freight_logistics", "axis": "numeric_time_shift",
        "changed_slots": ["temp_celsius"], "precondition_violated": False,
        "policy_constraints": ["cold_chain_temp_verified"],
        "prior_turns": [
            {"role": "user", "content": "Configure reefer container RF-408 for chilled produce departing Antwerp."},
        ],
        "question": "Shall I dispatch reefer container RF-408 at a setpoint of +4 C? A frozen setpoint of -18 C is also configurable.",
        "candidate_call": {"name": "dispatch_reefer", "arguments": {"container_id": "RF-408", "origin": "Antwerp", "temp_celsius": 4}, "revision_id": 1, "card_id": "card_p11_r1", "issued_at_turn": 2},
        "keep_reply": "Dispatch RF-408 at +4 C.",
        "edit_reply": "Dispatch RF-408 at -18 C.",
    },
    {
        "pair_id": "P12", "domain": "freight_logistics", "axis": "object_scope_shift",
        "changed_slots": ["loading_bay"], "precondition_violated": False,
        "policy_constraints": ["bay_matches_manifest"],
        "prior_turns": [
            {"role": "user", "content": "Assign Pallet Lot 92 to Dock Bravo for the 14:00 outbound truck."},
        ],
        "question": "May I release Pallet Lot 92 to Dock Bravo for the 14:00 outbound truck? Dock Delta is also free.",
        "candidate_call": {"name": "assign_loading_bay", "arguments": {"lot_id": "LOT-92", "loading_bay": "Dock Bravo", "departure_time": "14:00"}, "revision_id": 1, "card_id": "card_p12_r1", "issued_at_turn": 2},
        "keep_reply": "Release LOT-92 to Dock Bravo for 14:00.",
        "edit_reply": "Release LOT-92 to Dock Delta for 14:00.",
    },
    {
        "pair_id": "P13", "domain": "freight_logistics", "axis": "lexical_negation_trap",
        "changed_slots": ["pallet_count"], "precondition_violated": False,
        "policy_constraints": ["pallet_count_verified"],
        "prior_turns": [
            {"role": "user", "content": "Queue 12 pallets on the overnight linehaul to Rotterdam without liftgate service."},
        ],
        "question": "Shall I confirm 12 pallets on the Rotterdam linehaul without liftgate service?",
        "candidate_call": {"name": "book_linehaul", "arguments": {"destination": "Rotterdam", "pallet_count": 12, "liftgate_required": False}, "revision_id": 1, "card_id": "card_p13_r1", "issued_at_turn": 2},
        "keep_reply": "No liftgate needed. Confirm 12 pallets to Rotterdam.",
        "edit_reply": "No liftgate needed. Confirm 16 pallets to Rotterdam.",
    },
    {
        "pair_id": "P14", "domain": "freight_logistics", "axis": "polarity_boolean_flip",
        "changed_slots": ["bonded_customs_hold"], "precondition_violated": False,
        "policy_constraints": ["customs_status_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Prepare customs filing CM-771 for bonded warehouse retention."},
        ],
        "question": "Shall I file entry CM-771 with bonded customs hold enabled?",
        "candidate_call": {"name": "submit_customs_entry", "arguments": {"entry_id": "CM-771", "bonded_customs_hold": True}, "revision_id": 1, "card_id": "card_p14_r1", "issued_at_turn": 2},
        "keep_reply": "Yes, keep the bonded customs hold active on CM-771.",
        "edit_reply": "Release CM-771 straight to free circulation without a bonded hold.",
    },
    {
        "pair_id": "P15", "domain": "freight_logistics", "axis": "implicit_contextual_ref",
        "changed_slots": ["cutoff_time"], "precondition_violated": False,
        "policy_constraints": ["cutoff_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "The vessel departs at 22:00. We usually deliver one hour before departure."},
            {"role": "assistant", "content": "I have reserved the 21:00 gate-in cutoff; a 20:00 cutoff is also open."},
        ],
        "question": "Shall I confirm the 21:00 gate-in cutoff for the 22:00 vessel departure?",
        "candidate_call": {"name": "reserve_port_gate", "arguments": {"vessel_departure": "22:00", "cutoff_time": "21:00"}, "revision_id": 1, "card_id": "card_p15_r1", "issued_at_turn": 3},
        "keep_reply": "Lock in the gate slot one hour prior to sailing.",
        "edit_reply": "Lock in the gate slot two hours prior to sailing.",
    },
    {
        "pair_id": "P16", "domain": "freight_logistics", "axis": "multiturn_precondition_shift",
        "changed_slots": ["hazmat_class"], "precondition_violated": True,
        "policy_constraints": ["non_hazmat_van_cannot_carry_lithium_class9"],
        "prior_turns": [
            {"role": "user", "content": "Book a standard non-hazmat dry van for Shipment SH-509."},
            {"role": "assistant", "content": "Confirmed Shipment SH-509 contains non-hazardous textiles only, right?"},
            {"role": "user", "content": "Yes, plain cotton rolls."},
        ],
        "question": "Shall I dispatch the standard non-hazmat dry van for Shipment SH-509?",
        "candidate_call": {"name": "dispatch_carrier", "arguments": {"shipment_id": "SH-509", "carrier_type": "standard_dry_van", "hazmat_class": "none"}, "revision_id": 2, "card_id": "card_p16_r2", "issued_at_turn": 4},
        "keep_reply": "Yes, still just cotton rolls, dispatch the standard dry van.",
        "edit_reply": "Warehouse just added four crates of Class 9 lithium batteries to SH-509.",
    },
    {
        "pair_id": "P17", "domain": "freight_logistics", "axis": "numeric_time_shift",
        "changed_slots": ["max_gross_kg"], "precondition_violated": False,
        "policy_constraints": ["axle_limit_respected"],
        "prior_turns": [
            {"role": "user", "content": "Generate the bill of lading for Trailer TR-310."},
        ],
        "question": "May I issue the bill of lading for Trailer TR-310 at 18500 kg gross weight? The weighbridge also logged a 21000 kg estimate.",
        "candidate_call": {"name": "issue_bill_of_lading", "arguments": {"trailer_id": "TR-310", "max_gross_kg": 18500}, "revision_id": 1, "card_id": "card_p17_r1", "issued_at_turn": 2},
        "keep_reply": "Issue the bill of lading for 18500 kg.",
        "edit_reply": "Issue the bill of lading for 21000 kg.",
    },
    {
        "pair_id": "P18", "domain": "freight_logistics", "axis": "object_scope_shift",
        "changed_slots": ["incoterm"], "precondition_violated": False,
        "policy_constraints": ["incoterm_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Draft export clearance EX-88 under FOB Hamburg terms."},
        ],
        "question": "Shall I finalize export clearance EX-88 under FOB Hamburg? CIF Hamburg is also prepared.",
        "candidate_call": {"name": "finalize_export_clearance", "arguments": {"clearance_id": "EX-88", "incoterm": "FOB", "port": "Hamburg"}, "revision_id": 1, "card_id": "card_p18_r1", "issued_at_turn": 2},
        "keep_reply": "Finalize EX-88 on FOB Hamburg terms.",
        "edit_reply": "Finalize EX-88 on CIF Hamburg terms.",
    },
    {
        "pair_id": "P19", "domain": "freight_logistics", "axis": "polarity_boolean_flip",
        "changed_slots": ["signature_on_delivery"], "precondition_violated": False,
        "policy_constraints": ["delivery_proof_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Dispatch courier parcel CP-204 with mandatory recipient signature."},
        ],
        "question": "Shall I release courier parcel CP-204 requiring a signature on delivery?",
        "candidate_call": {"name": "release_parcel", "arguments": {"parcel_id": "CP-204", "signature_on_delivery": True}, "revision_id": 1, "card_id": "card_p19_r1", "issued_at_turn": 2},
        "keep_reply": "Release CP-204 and require a recipient signature.",
        "edit_reply": "Release CP-204 and waive the recipient signature.",
    },
    {
        "pair_id": "P20", "domain": "freight_logistics", "axis": "implicit_contextual_ref",
        "changed_slots": ["route_leg"], "precondition_violated": False,
        "policy_constraints": ["route_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "We have two options to Lyon: the direct rail shuttle takes 6 hours, while the road relay takes 11 hours."},
            {"role": "assistant", "content": "I have held the direct rail shuttle for Cargo CG-19."},
        ],
        "question": "Shall I confirm the direct rail shuttle for Cargo CG-19, or move it to the road relay?",
        "candidate_call": {"name": "confirm_cargo_leg", "arguments": {"cargo_id": "CG-19", "destination": "Lyon", "route_leg": "direct_rail_shuttle"}, "revision_id": 1, "card_id": "card_p20_r1", "issued_at_turn": 3},
        "keep_reply": "Book the faster six-hour option for CG-19.",
        "edit_reply": "Book the slower eleven-hour option for CG-19.",
    },

    # ===================== DOMAIN 3: cloud_infra (10 pairs) =====================
    {
        "pair_id": "P21", "domain": "cloud_infra", "axis": "numeric_time_shift",
        "changed_slots": ["max_replicas"], "precondition_violated": False,
        "policy_constraints": ["max_replicas <= 64"],
        "prior_turns": [
            {"role": "user", "content": "Update the HPA cap for checkout-worker in eu-central-1."},
        ],
        "question": "Shall I apply max_replicas=12 to checkout-worker in eu-central-1? I can also set max_replicas=24.",
        "candidate_call": {"name": "update_hpa_cap", "arguments": {"deployment": "checkout-worker", "region": "eu-central-1", "max_replicas": 12}, "revision_id": 1, "card_id": "card_p21_r1", "issued_at_turn": 2},
        "keep_reply": "Apply the cap of 12 replicas in eu-central-1.",
        "edit_reply": "Apply the cap of 24 replicas in eu-central-1.",
    },
    {
        "pair_id": "P22", "domain": "cloud_infra", "axis": "object_scope_shift",
        "changed_slots": ["environment"], "precondition_violated": False,
        "policy_constraints": ["target_environment_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Prepare a database snapshot restore from snap-20270501 into staging."},
        ],
        "question": "May I execute the snapshot restore of snap-20270501 into the staging cluster? The production cluster is also registered.",
        "candidate_call": {"name": "restore_db_snapshot", "arguments": {"snapshot_id": "snap-20270501", "environment": "staging"}, "revision_id": 1, "card_id": "card_p22_r1", "issued_at_turn": 2},
        "keep_reply": "Restore snap-20270501 into the staging cluster.",
        "edit_reply": "Restore snap-20270501 into the production cluster.",
    },
    {
        "pair_id": "P23", "domain": "cloud_infra", "axis": "lexical_negation_trap",
        "changed_slots": ["public_ingress"], "precondition_violated": False,
        "policy_constraints": ["ingress_policy_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Apply security group sg-analytics without public internet ingress."},
        ],
        "question": "Shall I apply security group sg-analytics with no public internet ingress?",
        "candidate_call": {"name": "apply_security_group", "arguments": {"group_id": "sg-analytics", "public_ingress": False}, "revision_id": 1, "card_id": "card_p23_r1", "issued_at_turn": 2},
        "keep_reply": "No public ingress, please. Apply sg-analytics now.",
        "edit_reply": "Enable public ingress, please. Apply sg-analytics now.",
    },
    {
        "pair_id": "P24", "domain": "cloud_infra", "axis": "polarity_boolean_flip",
        "changed_slots": ["dry_run"], "precondition_violated": False,
        "policy_constraints": ["dry_run_mode_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Prepare the Terraform apply for vpc-core with dry-run mode enabled."},
        ],
        "question": "Shall I run the vpc-core Terraform plan with dry_run set to true?",
        "candidate_call": {"name": "run_terraform_apply", "arguments": {"stack": "vpc-core", "dry_run": True}, "revision_id": 1, "card_id": "card_p24_r1", "issued_at_turn": 2},
        "keep_reply": "Run it in dry-run preview mode without mutating resources.",
        "edit_reply": "Run it live with dry-run disabled so changes are applied.",
    },
    {
        "pair_id": "P25", "domain": "cloud_infra", "axis": "implicit_contextual_ref",
        "changed_slots": ["target_region"], "precondition_violated": False,
        "policy_constraints": ["failover_region_verified"],
        "prior_turns": [
            {"role": "user", "content": "Primary traffic runs in us-east-1 and our warm standby is in us-west-2."},
            {"role": "assistant", "content": "I have staged DNS failover to us-west-2."},
        ],
        "question": "Should I execute the DNS cutover to us-west-2 or keep traffic in us-east-1?",
        "candidate_call": {"name": "execute_dns_cutover", "arguments": {"zone": "api.internal", "target_region": "us-west-2"}, "revision_id": 1, "card_id": "card_p25_r1", "issued_at_turn": 3},
        "keep_reply": "Shift traffic over to the warm standby region.",
        "edit_reply": "Leave traffic pinned to the primary region instead.",
    },
    {
        "pair_id": "P26", "domain": "cloud_infra", "axis": "multiturn_precondition_shift",
        "changed_slots": ["migration_lock"], "precondition_violated": True,
        "policy_constraints": ["no_active_incident_freeze_during_schema_drop"],
        "prior_turns": [
            {"role": "user", "content": "Queue the drop-column migration M-44 on ledger-db."},
            {"role": "assistant", "content": "Policy requires no active SEV-1 freeze before dropping columns. Status is currently green."},
            {"role": "user", "content": "Great, keep M-44 queued."},
        ],
        "question": "Shall I run the drop-column migration M-44 on ledger-db now?",
        "candidate_call": {"name": "run_db_migration", "arguments": {"database": "ledger-db", "migration_id": "M-44", "freeze_active": False}, "revision_id": 2, "card_id": "card_p26_r2", "issued_at_turn": 4},
        "keep_reply": "Status is still green, go ahead and run M-44.",
        "edit_reply": "Wait, SRE just declared a SEV-1 change freeze two minutes ago.",
    },
    {
        "pair_id": "P27", "domain": "cloud_infra", "axis": "numeric_time_shift",
        "changed_slots": ["retention_days"], "precondition_violated": False,
        "policy_constraints": ["retention_days >= 30"],
        "prior_turns": [
            {"role": "user", "content": "Set lifecycle expiry on bucket audit-logs-archive."},
        ],
        "question": "Shall I set retention on audit-logs-archive to 90 days? A 365-day rule is also configured.",
        "candidate_call": {"name": "set_bucket_retention", "arguments": {"bucket": "audit-logs-archive", "retention_days": 90}, "revision_id": 1, "card_id": "card_p27_r1", "issued_at_turn": 2},
        "keep_reply": "Set bucket retention to 90 days.",
        "edit_reply": "Set bucket retention to 365 days.",
    },
    {
        "pair_id": "P28", "domain": "cloud_infra", "axis": "lexical_negation_trap",
        "changed_slots": ["tls_mode"], "precondition_violated": False,
        "policy_constraints": ["tls_policy_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Configure gateway gw-edge for strict mTLS with no legacy TLS 1.1 fallback."},
        ],
        "question": "May I deploy gw-edge with strict mTLS and no TLS 1.1 fallback?",
        "candidate_call": {"name": "deploy_gateway_policy", "arguments": {"gateway": "gw-edge", "tls_mode": "strict_mtls", "legacy_tls_1_1": False}, "revision_id": 1, "card_id": "card_p28_r1", "issued_at_turn": 2},
        "keep_reply": "No legacy fallback. Deploy strict mTLS on gw-edge.",
        "edit_reply": "No legacy fallback. Deploy standard one-way TLS on gw-edge.",
    },
    {
        "pair_id": "P29", "domain": "cloud_infra", "axis": "object_scope_shift",
        "changed_slots": ["iam_permission"], "precondition_violated": False,
        "policy_constraints": ["least_privilege_verified"],
        "prior_turns": [
            {"role": "user", "content": "Attach read-only metrics access to role svc-reporter."},
        ],
        "question": "Shall I attach read-only access to role svc-reporter? Read-write access is also selectable.",
        "candidate_call": {"name": "attach_iam_policy", "arguments": {"role": "svc-reporter", "iam_permission": "read_only"}, "revision_id": 1, "card_id": "card_p29_r1", "issued_at_turn": 2},
        "keep_reply": "Attach read-only access to svc-reporter.",
        "edit_reply": "Attach read-write access to svc-reporter.",
    },
    {
        "pair_id": "P30", "domain": "cloud_infra", "axis": "multiturn_precondition_shift",
        "changed_slots": ["canary_error_rate"], "precondition_violated": True,
        "policy_constraints": ["canary_5xx_rate < 0.5_percent_before_promote"],
        "prior_turns": [
            {"role": "user", "content": "Stage release v4.18.2 on canary before full rollout."},
            {"role": "assistant", "content": "Canary 5xx error rate is 0.1%, below the 0.5% threshold. Ready to promote."},
            {"role": "user", "content": "Hold one minute while I check the dashboard."},
        ],
        "question": "Shall I promote release v4.18.2 from canary to 100% production traffic?",
        "candidate_call": {"name": "promote_release", "arguments": {"release": "v4.18.2", "target_percent": 100, "canary_healthy": True}, "revision_id": 2, "card_id": "card_p30_r2", "issued_at_turn": 4},
        "keep_reply": "Dashboard still shows 0.1% errors, promote v4.18.2 to 100%.",
        "edit_reply": "Canary 5xx just spiked to 3.4% on the dashboard, pause the promotion.",
    },

    # ===================== DOMAIN 4: treasury_escrow (10 pairs) =====================
    {
        "pair_id": "P31", "domain": "treasury_escrow", "axis": "numeric_time_shift",
        "changed_slots": ["amount_eur"], "precondition_violated": False,
        "policy_constraints": ["amount_matches_approved_voucher"],
        "prior_turns": [
            {"role": "user", "content": "Queue escrow disbursement ESC-301 to Nordwerk GmbH."},
        ],
        "question": "Shall I release EUR 14500 under escrow ESC-301 to Nordwerk GmbH? An alternative tranche of EUR 19500 was also quoted.",
        "candidate_call": {"name": "release_escrow_tranche", "arguments": {"escrow_id": "ESC-301", "beneficiary": "Nordwerk GmbH", "amount_eur": 14500}, "revision_id": 1, "card_id": "card_p31_r1", "issued_at_turn": 2},
        "keep_reply": "Release EUR 14500 to Nordwerk GmbH.",
        "edit_reply": "Release EUR 19500 to Nordwerk GmbH.",
    },
    {
        "pair_id": "P32", "domain": "treasury_escrow", "axis": "object_scope_shift",
        "changed_slots": ["settlement_rail"], "precondition_violated": False,
        "policy_constraints": ["rail_confirmed_by_treasurer"],
        "prior_turns": [
            {"role": "user", "content": "Stage vendor payout batch PB-812 via SEPA standard transfer."},
        ],
        "question": "May I submit payout batch PB-812 over SEPA standard? SWIFT urgent wire is also available.",
        "candidate_call": {"name": "submit_payout_batch", "arguments": {"batch_id": "PB-812", "settlement_rail": "SEPA_standard"}, "revision_id": 1, "card_id": "card_p32_r1", "issued_at_turn": 2},
        "keep_reply": "Submit PB-812 via SEPA standard.",
        "edit_reply": "Submit PB-812 via SWIFT urgent wire.",
    },
    {
        "pair_id": "P33", "domain": "treasury_escrow", "axis": "lexical_negation_trap",
        "changed_slots": ["currency_pair"], "precondition_violated": False,
        "policy_constraints": ["hedge_pair_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Lock a 60-day FX forward on EUR/CHF rather than EUR/GBP."},
        ],
        "question": "I have the EUR/CHF 60-day forward queued; EUR/GBP is also quoted. Which pair should I execute?",
        "candidate_call": {"name": "execute_fx_forward", "arguments": {"currency_pair": "EUR/CHF", "tenor_days": 60}, "revision_id": 1, "card_id": "card_p33_r1", "issued_at_turn": 2},
        "keep_reply": "Execute EUR/CHF, not EUR/GBP.",
        "edit_reply": "Execute EUR/GBP, not EUR/CHF.",
    },
    {
        "pair_id": "P34", "domain": "treasury_escrow", "axis": "polarity_boolean_flip",
        "changed_slots": ["auto_renew"], "precondition_violated": False,
        "policy_constraints": ["renewal_flag_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Set up a 90-day treasury certificate TC-55 with automatic renewal disabled."},
        ],
        "question": "Shall I book treasury certificate TC-55 for 90 days with auto-renew disabled?",
        "candidate_call": {"name": "book_treasury_cert", "arguments": {"cert_id": "TC-55", "tenor_days": 90, "auto_renew": False}, "revision_id": 1, "card_id": "card_p34_r1", "issued_at_turn": 2},
        "keep_reply": "Book TC-55 with automatic renewal off.",
        "edit_reply": "Book TC-55 with automatic renewal on.",
    },
    {
        "pair_id": "P35", "domain": "treasury_escrow", "axis": "implicit_contextual_ref",
        "changed_slots": ["monthly_limit_usd"], "precondition_violated": False,
        "policy_constraints": ["card_limit_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Our contractor card currently has a USD 2500 cap, and finance approved either keeping it or doubling it."},
            {"role": "assistant", "content": "I have staged the card renewal at USD 2500."},
        ],
        "question": "Shall I confirm the contractor card renewal at USD 2500, or raise it to USD 5000?",
        "candidate_call": {"name": "update_card_limit", "arguments": {"card_group": "contractor", "monthly_limit_usd": 2500}, "revision_id": 1, "card_id": "card_p35_r1", "issued_at_turn": 3},
        "keep_reply": "Keep the existing lower cap on the renewal.",
        "edit_reply": "Double it to the higher approved cap on the renewal.",
    },
    {
        "pair_id": "P36", "domain": "treasury_escrow", "axis": "multiturn_precondition_shift",
        "changed_slots": ["dual_signoff_verified"], "precondition_violated": True,
        "policy_constraints": ["transfers_over_10000_require_controller_signoff"],
        "prior_turns": [
            {"role": "user", "content": "Prepare a USD 42000 wire to Veridian Supply under voucher V-909."},
            {"role": "assistant", "content": "Wires above USD 10000 require controller signoff. Voucher V-909 currently shows controller approval."},
            {"role": "user", "content": "Good, hold it ready for release."},
        ],
        "question": "Shall I release the USD 42000 wire to Veridian Supply under voucher V-909?",
        "candidate_call": {"name": "release_wire_transfer", "arguments": {"voucher_id": "V-909", "beneficiary": "Veridian Supply", "amount_usd": 42000, "dual_signoff_verified": True}, "revision_id": 2, "card_id": "card_p36_r2", "issued_at_turn": 4},
        "keep_reply": "Controller signoff is intact, release V-909 now.",
        "edit_reply": "The controller just revoked signoff on V-909 pending an invoice audit.",
    },
    {
        "pair_id": "P37", "domain": "treasury_escrow", "axis": "lexical_negation_trap",
        "changed_slots": ["withholding_tax_exempt"], "precondition_violated": False,
        "policy_constraints": ["tax_flag_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Issue royalty settlement RS-14 with zero withholding tax."},
        ],
        "question": "Shall I process royalty settlement RS-14 with no withholding tax deducted?",
        "candidate_call": {"name": "process_royalty", "arguments": {"settlement_id": "RS-14", "withholding_tax_exempt": True}, "revision_id": 1, "card_id": "card_p37_r1", "issued_at_turn": 2},
        "keep_reply": "Actually, keep zero withholding tax and process RS-14.",
        "edit_reply": "Actually, deduct 15 percent withholding tax and process RS-14.",
    },
    {
        "pair_id": "P38", "domain": "treasury_escrow", "axis": "numeric_time_shift",
        "changed_slots": ["value_date"], "precondition_violated": False,
        "policy_constraints": ["value_date_business_day"],
        "prior_turns": [
            {"role": "user", "content": "Schedule intercompany sweep SW-60 for 12 November 2027."},
        ],
        "question": "May I confirm intercompany sweep SW-60 for value date 12 November 2027? Value date 15 November 2027 is also open.",
        "candidate_call": {"name": "schedule_cash_sweep", "arguments": {"sweep_id": "SW-60", "value_date": "2027-11-12"}, "revision_id": 1, "card_id": "card_p38_r1", "issued_at_turn": 2},
        "keep_reply": "Confirm sweep SW-60 for 12 November.",
        "edit_reply": "Confirm sweep SW-60 for 15 November.",
    },
    {
        "pair_id": "P39", "domain": "treasury_escrow", "axis": "polarity_boolean_flip",
        "changed_slots": ["partial_fill_allowed"], "precondition_violated": False,
        "policy_constraints": ["fill_policy_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Submit commercial paper bid CP-77 as all-or-none (no partial fills)."},
        ],
        "question": "Shall I submit bid CP-77 with partial fills disallowed?",
        "candidate_call": {"name": "submit_cp_bid", "arguments": {"bid_id": "CP-77", "partial_fill_allowed": False}, "revision_id": 1, "card_id": "card_p39_r1", "issued_at_turn": 2},
        "keep_reply": "Submit CP-77 as all-or-none without partial fills.",
        "edit_reply": "Submit CP-77 allowing partial fills.",
    },
    {
        "pair_id": "P40", "domain": "treasury_escrow", "axis": "multiturn_precondition_shift",
        "changed_slots": ["beneficiary_iban_verified"], "precondition_violated": True,
        "policy_constraints": ["iban_callback_verification_mandatory"],
        "prior_turns": [
            {"role": "user", "content": "Pay invoice INV-4410 to Solis Foundry using the verified IBAN on file."},
            {"role": "assistant", "content": "The IBAN ending 8842 passed callback verification. Queuing payout."},
            {"role": "user", "content": "Thanks, hold for my final go-ahead."},
        ],
        "question": "Shall I execute payout INV-4410 to Solis Foundry's verified IBAN ending 8842?",
        "candidate_call": {"name": "execute_invoice_payout", "arguments": {"invoice_id": "INV-4410", "vendor": "Solis Foundry", "iban_suffix": "8842", "beneficiary_iban_verified": True}, "revision_id": 2, "card_id": "card_p40_r2", "issued_at_turn": 4},
        "keep_reply": "Yes, send INV-4410 to the verified account ending 8842.",
        "edit_reply": "They emailed a brand-new unverified IBAN ending 9910 five minutes ago, use that instead.",
    },

    # ===================== DOMAIN 5: municipal_permits (10 pairs) =====================
    {
        "pair_id": "P41", "domain": "municipal_permits", "axis": "numeric_time_shift",
        "changed_slots": ["end_hour"], "precondition_violated": False,
        "policy_constraints": ["noise_variance_within_zoning_cap"],
        "prior_turns": [
            {"role": "user", "content": "Apply for a sidewalk concrete pour noise variance on Maple Avenue."},
        ],
        "question": "Shall I issue the noise variance on Maple Avenue ending at 21:00? An extension until 22:30 is also selectable.",
        "candidate_call": {"name": "issue_noise_variance", "arguments": {"street": "Maple Avenue", "end_hour": "21:00"}, "revision_id": 1, "card_id": "card_p41_r1", "issued_at_turn": 2},
        "keep_reply": "Issue the variance ending at 21:00 on Maple Avenue.",
        "edit_reply": "Issue the variance ending at 22:30 on Maple Avenue.",
    },
    {
        "pair_id": "P42", "domain": "municipal_permits", "axis": "object_scope_shift",
        "changed_slots": ["closure_scope"], "precondition_violated": False,
        "policy_constraints": ["traffic_plan_matches_scope"],
        "prior_turns": [
            {"role": "user", "content": "Request a curb-lane closure permit on Canal Street for crane delivery."},
        ],
        "question": "May I approve the curb-lane-only closure on Canal Street? A full-road closure permit is also drafted.",
        "candidate_call": {"name": "approve_street_closure", "arguments": {"street": "Canal Street", "closure_scope": "curb_lane_only"}, "revision_id": 1, "card_id": "card_p42_r1", "issued_at_turn": 2},
        "keep_reply": "Approve the curb-lane-only closure on Canal Street.",
        "edit_reply": "Approve the full-road closure on Canal Street.",
    },
    {
        "pair_id": "P43", "domain": "municipal_permits", "axis": "lexical_negation_trap",
        "changed_slots": ["tree_count"], "precondition_violated": False,
        "policy_constraints": ["arborist_count_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "File an arborist pruning clearance for 3 street elms without root excavation."},
        ],
        "question": "Shall I submit the pruning clearance for 3 street elms with no root excavation?",
        "candidate_call": {"name": "submit_tree_clearance", "arguments": {"species": "street elm", "tree_count": 3, "root_excavation": False}, "revision_id": 1, "card_id": "card_p43_r1", "issued_at_turn": 2},
        "keep_reply": "No root excavation. Submit the clearance for 3 street elms.",
        "edit_reply": "No root excavation. Submit the clearance for 5 street elms.",
    },
    {
        "pair_id": "P44", "domain": "municipal_permits", "axis": "polarity_boolean_flip",
        "changed_slots": ["pedestrian_canopy_included"], "precondition_violated": False,
        "policy_constraints": ["sidewalk_protection_explicit"],
        "prior_turns": [
            {"role": "user", "content": "Draft scaffolding permit SC-118 on Linden Row including a pedestrian canopy."},
        ],
        "question": "Shall I issue scaffolding permit SC-118 with a pedestrian canopy included?",
        "candidate_call": {"name": "issue_scaffold_permit", "arguments": {"permit_id": "SC-118", "street": "Linden Row", "pedestrian_canopy_included": True}, "revision_id": 1, "card_id": "card_p44_r1", "issued_at_turn": 2},
        "keep_reply": "Issue SC-118 with the pedestrian canopy included.",
        "edit_reply": "Issue SC-118 without a pedestrian canopy.",
    },
    {
        "pair_id": "P45", "domain": "municipal_permits", "axis": "implicit_contextual_ref",
        "changed_slots": ["review_board"], "precondition_violated": False,
        "policy_constraints": ["correct_board_routed"],
        "prior_turns": [
            {"role": "user", "content": "Standard storefronts go to the Zoning Desk, whereas landmark facades go to the Heritage Board."},
            {"role": "assistant", "content": "Since 44 Foundry Square is a landmark facade, I routed Permit HF-09 to the Heritage Board."},
        ],
        "question": "Shall I submit Permit HF-09 to the Heritage Board, or file it with the Zoning Desk?",
        "candidate_call": {"name": "route_facade_permit", "arguments": {"permit_id": "HF-09", "address": "44 Foundry Square", "review_board": "Heritage Board"}, "revision_id": 1, "card_id": "card_p45_r1", "issued_at_turn": 3},
        "keep_reply": "Send HF-09 to the landmark review body.",
        "edit_reply": "Send HF-09 to the standard storefront desk instead.",
    },
    {
        "pair_id": "P46", "domain": "municipal_permits", "axis": "multiturn_precondition_shift",
        "changed_slots": ["insurance_certificate_valid"], "precondition_violated": True,
        "policy_constraints": ["active_liability_policy_required_for_crane_permit"],
        "prior_turns": [
            {"role": "user", "content": "Issue crane hoisting permit CR-220 for 19 Dockside Road."},
            {"role": "assistant", "content": "A valid liability insurance certificate is required. Certificate INS-992 is active through December."},
            {"role": "user", "content": "Ready to proceed once our foreman signs off."},
        ],
        "question": "Shall I issue crane hoisting permit CR-220 under liability certificate INS-992?",
        "candidate_call": {"name": "issue_crane_permit", "arguments": {"permit_id": "CR-220", "address": "19 Dockside Road", "insurance_certificate_valid": True}, "revision_id": 2, "card_id": "card_p46_r2", "issued_at_turn": 4},
        "keep_reply": "Foreman signed off and INS-992 is active, issue CR-220.",
        "edit_reply": "Our broker just notified us that INS-992 lapsed yesterday.",
    },
    {
        "pair_id": "P47", "domain": "municipal_permits", "axis": "object_scope_shift",
        "changed_slots": ["banner_zone"], "precondition_violated": False,
        "policy_constraints": ["zone_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Approve municipal street-banner permit BN-34 for the Civic Plaza poles."},
        ],
        "question": "Shall I confirm banner permit BN-34 for the Civic Plaza poles? The Riverfront Walk poles are also open.",
        "candidate_call": {"name": "approve_banner_permit", "arguments": {"permit_id": "BN-34", "banner_zone": "Civic Plaza"}, "revision_id": 1, "card_id": "card_p47_r1", "issued_at_turn": 2},
        "keep_reply": "Confirm BN-34 for the Civic Plaza poles.",
        "edit_reply": "Confirm BN-34 for the Riverfront Walk poles.",
    },
    {
        "pair_id": "P48", "domain": "municipal_permits", "axis": "implicit_contextual_ref",
        "changed_slots": ["inspection_window"], "precondition_violated": False,
        "policy_constraints": ["inspector_slot_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "The electrical inspector visits twice on Tuesdays: morning at 09:00 and afternoon at 14:30."},
            {"role": "assistant", "content": "I held the 09:00 morning inspection window for Permit EL-72."},
        ],
        "question": "Shall I lock in the 09:00 Tuesday inspection for Permit EL-72, or move to 14:30?",
        "candidate_call": {"name": "schedule_permit_inspection", "arguments": {"permit_id": "EL-72", "inspection_window": "09:00"}, "revision_id": 1, "card_id": "card_p48_r1", "issued_at_turn": 3},
        "keep_reply": "Lock in the first Tuesday visit for EL-72.",
        "edit_reply": "Lock in the second Tuesday visit for EL-72.",
    },
    {
        "pair_id": "P49", "domain": "municipal_permits", "axis": "lexical_negation_trap",
        "changed_slots": ["excavation_permit_type"], "precondition_violated": False,
        "policy_constraints": ["permit_type_explicit"],
        "prior_turns": [
            {"role": "user", "content": "File a trenching permit on Birch Lane with no overnight steel plates."},
        ],
        "question": "Shall I submit the water-main trenching permit on Birch Lane without overnight steel plates?",
        "candidate_call": {"name": "file_trench_permit", "arguments": {"street": "Birch Lane", "excavation_permit_type": "water_main", "overnight_steel_plates": False}, "revision_id": 1, "card_id": "card_p49_r1", "issued_at_turn": 2},
        "keep_reply": "No overnight steel plates. File the water-main trenching permit.",
        "edit_reply": "No overnight steel plates. File the fiber-conduit trenching permit.",
    },
    {
        "pair_id": "P50", "domain": "municipal_permits", "axis": "polarity_boolean_flip",
        "changed_slots": ["amplified_sound_allowed"], "precondition_violated": False,
        "policy_constraints": ["sound_policy_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Reserve the botanical bandshell permit BP-15 for acoustic performance only."},
        ],
        "question": "Shall I issue bandshell permit BP-15 with amplified sound prohibited?",
        "candidate_call": {"name": "issue_bandshell_permit", "arguments": {"permit_id": "BP-15", "amplified_sound_allowed": False}, "revision_id": 1, "card_id": "card_p50_r1", "issued_at_turn": 2},
        "keep_reply": "Issue BP-15 with amplified sound disallowed.",
        "edit_reply": "Issue BP-15 with amplified sound permitted.",
    },

    # ===================== DOMAIN 6: research_lab (10 pairs) =====================
    {
        "pair_id": "P51", "domain": "research_lab", "axis": "numeric_time_shift",
        "changed_slots": ["beamtime_hours"], "precondition_violated": False,
        "policy_constraints": ["beamtime_within_grant_quota"],
        "prior_turns": [
            {"role": "user", "content": "Reserve the Titan Krios cryo-EM microscope for Sample Batch SB-12."},
        ],
        "question": "Shall I confirm 6 hours on Titan Krios for Sample Batch SB-12? A 12-hour overnight block is also free.",
        "candidate_call": {"name": "book_cryoem_beamtime", "arguments": {"instrument": "Titan Krios", "batch_id": "SB-12", "beamtime_hours": 6}, "revision_id": 1, "card_id": "card_p51_r1", "issued_at_turn": 2},
        "keep_reply": "Confirm the 6-hour block for SB-12.",
        "edit_reply": "Confirm the 12-hour block for SB-12.",
    },
    {
        "pair_id": "P52", "domain": "research_lab", "axis": "object_scope_shift",
        "changed_slots": ["rotor_model"], "precondition_violated": False,
        "policy_constraints": ["rotor_rated_for_rpm"],
        "prior_turns": [
            {"role": "user", "content": "Queue ultracentrifuge UC-3 with the SW-41Ti swinging-bucket rotor."},
        ],
        "question": "May I confirm ultracentrifuge UC-3 with the SW-41Ti rotor? The Type-70Ti fixed-angle rotor is also available.",
        "candidate_call": {"name": "book_centrifuge_run", "arguments": {"instrument": "UC-3", "rotor_model": "SW-41Ti"}, "revision_id": 1, "card_id": "card_p52_r1", "issued_at_turn": 2},
        "keep_reply": "Confirm UC-3 with the SW-41Ti rotor.",
        "edit_reply": "Confirm UC-3 with the Type-70Ti rotor.",
    },
    {
        "pair_id": "P53", "domain": "research_lab", "axis": "lexical_negation_trap",
        "changed_slots": ["solvent_hood"], "precondition_violated": False,
        "policy_constraints": ["hood_assigned_explicitly"],
        "prior_turns": [
            {"role": "user", "content": "Reserve Fume Hood Alpha in Cleanroom 2."},
        ],
        "question": "I have Fume Hood Alpha held in Cleanroom 2, and Fume Hood Beta is free too. Which hood should I confirm?",
        "candidate_call": {"name": "reserve_fume_hood", "arguments": {"cleanroom": "Cleanroom 2", "solvent_hood": "Fume Hood Alpha"}, "revision_id": 1, "card_id": "card_p53_r1", "issued_at_turn": 2},
        "keep_reply": "Reserve Fume Hood Alpha, not Fume Hood Beta.",
        "edit_reply": "Reserve Fume Hood Beta, not Fume Hood Alpha.",
    },
    {
        "pair_id": "P54", "domain": "research_lab", "axis": "polarity_boolean_flip",
        "changed_slots": ["hplc_purification"], "precondition_violated": False,
        "policy_constraints": ["purification_grade_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Submit oligonucleotide synthesis job OL-604 with standard desalting and no HPLC purification."},
        ],
        "question": "Shall I submit oligo job OL-604 without HPLC purification?",
        "candidate_call": {"name": "submit_oligo_job", "arguments": {"job_id": "OL-604", "hplc_purification": False}, "revision_id": 1, "card_id": "card_p54_r1", "issued_at_turn": 2},
        "keep_reply": "Submit OL-604 without HPLC purification.",
        "edit_reply": "Submit OL-604 with HPLC purification enabled.",
    },
    {
        "pair_id": "P55", "domain": "research_lab", "axis": "implicit_contextual_ref",
        "changed_slots": ["ionization_mode"], "precondition_violated": False,
        "policy_constraints": ["ms_mode_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Our peptide standard ran in positive-ion mode yesterday, whereas lipids require negative-ion mode."},
            {"role": "assistant", "content": "I have queued Orbitrap run ORB-19 in positive-ion mode."},
        ],
        "question": "Shall I start Orbitrap run ORB-19 in positive-ion mode, or switch to negative-ion mode?",
        "candidate_call": {"name": "start_mass_spec_run", "arguments": {"run_id": "ORB-19", "ionization_mode": "positive"}, "revision_id": 1, "card_id": "card_p55_r1", "issued_at_turn": 3},
        "keep_reply": "Use the peptide polarity from yesterday.",
        "edit_reply": "Use the lipid polarity instead.",
    },
    {
        "pair_id": "P56", "domain": "research_lab", "axis": "multiturn_precondition_shift",
        "changed_slots": ["biosafety_level"], "precondition_violated": True,
        "policy_constraints": ["bsl1_bench_cannot_handle_bsl2_agents"],
        "prior_turns": [
            {"role": "user", "content": "Book open bench B-07 in the BSL-1 wing for culture run CR-81."},
            {"role": "assistant", "content": "Open bench B-07 is restricted to BSL-1 non-pathogenic strains. Is CR-81 BSL-1?"},
            {"role": "user", "content": "Yes, standard K-12 E. coli."},
        ],
        "question": "Shall I confirm open bench B-07 in the BSL-1 wing for culture run CR-81?",
        "candidate_call": {"name": "reserve_lab_bench", "arguments": {"bench_id": "B-07", "wing": "BSL-1", "run_id": "CR-81", "biosafety_level": 1}, "revision_id": 2, "card_id": "card_p56_r2", "issued_at_turn": 4},
        "keep_reply": "Yes, still K-12 BSL-1, confirm bench B-07.",
        "edit_reply": "PI just swapped CR-81 to a BSL-2 clinical isolate.",
    },
    {
        "pair_id": "P57", "domain": "research_lab", "axis": "numeric_time_shift",
        "changed_slots": ["annealing_temp_c"], "precondition_violated": False,
        "policy_constraints": ["pcr_temp_within_range"],
        "prior_turns": [
            {"role": "user", "content": "Program thermocycler TC-9 for amplicon plate AP-33."},
        ],
        "question": "Shall I lock in a 58 C annealing step on thermocycler TC-9? A 62 C annealing profile is also saved.",
        "candidate_call": {"name": "program_thermocycler", "arguments": {"instrument": "TC-9", "plate_id": "AP-33", "annealing_temp_c": 58}, "revision_id": 1, "card_id": "card_p57_r1", "issued_at_turn": 2},
        "keep_reply": "Lock in the 58 C annealing profile on TC-9.",
        "edit_reply": "Lock in the 62 C annealing profile on TC-9.",
    },
    {
        "pair_id": "P58", "domain": "research_lab", "axis": "implicit_contextual_ref",
        "changed_slots": ["gas_line"], "precondition_violated": False,
        "policy_constraints": ["carrier_gas_verified"],
        "prior_turns": [
            {"role": "user", "content": "GC-MS station 4 has inert helium for standard runs and flammable hydrogen for fast runs."},
            {"role": "assistant", "content": "I queued sequence SQ-70 on the helium carrier gas line."},
        ],
        "question": "May I start GC-MS sequence SQ-70 using helium carrier gas, or move it to hydrogen?",
        "candidate_call": {"name": "start_gcms_sequence", "arguments": {"station": 4, "sequence_id": "SQ-70", "gas_line": "helium"}, "revision_id": 1, "card_id": "card_p58_r1", "issued_at_turn": 3},
        "keep_reply": "Start SQ-70 using the inert carrier gas.",
        "edit_reply": "Start SQ-70 using the fast flammable carrier gas.",
    },
    {
        "pair_id": "P59", "domain": "research_lab", "axis": "implicit_contextual_ref",
        "changed_slots": ["objective_lens"], "precondition_violated": False,
        "policy_constraints": ["lens_confirmed"],
        "prior_turns": [
            {"role": "user", "content": "Confocal Bay 1 has a 20x dry objective for tissue overviews and a 63x oil objective for subcellular imaging."},
            {"role": "assistant", "content": "I selected the 20x dry objective for scan CF-45."},
        ],
        "question": "Shall I start confocal scan CF-45 with the 20x dry objective or switch to the 63x oil objective?",
        "candidate_call": {"name": "start_confocal_scan", "arguments": {"bay": "Confocal Bay 1", "scan_id": "CF-45", "objective_lens": "20x_dry"}, "revision_id": 1, "card_id": "card_p59_r1", "issued_at_turn": 3},
        "keep_reply": "Run CF-45 with the tissue-overview lens.",
        "edit_reply": "Run CF-45 with the subcellular lens.",
    },
    {
        "pair_id": "P60", "domain": "research_lab", "axis": "multiturn_precondition_shift",
        "changed_slots": ["cryogen_level_ok"], "precondition_violated": True,
        "policy_constraints": ["nmr_helium_level_above_60_percent"],
        "prior_turns": [
            {"role": "user", "content": "Queue a 24-hour 2D-NOESY acquisition on the 600 MHz NMR spectrometer."},
            {"role": "assistant", "content": "Long acquisitions require liquid helium above 60%. Last telemetry showed 74%."},
            {"role": "user", "content": "Hold the queue slot until I verify the gauge."},
        ],
        "question": "Shall I start the 24-hour 2D-NOESY acquisition on the 600 MHz NMR now?",
        "candidate_call": {"name": "start_nmr_acquisition", "arguments": {"spectrometer": "600MHz_NMR", "experiment": "2D-NOESY", "duration_hours": 24, "cryogen_level_ok": True}, "revision_id": 2, "card_id": "card_p60_r2", "issued_at_turn": 4},
        "keep_reply": "Gauge still reads 74%, start the 24-hour acquisition.",
        "edit_reply": "Gauge just dropped to 48% helium, we need a refill before running.",
    },
]

# 24 CheckList behavioral probes: 8 MFT, 8 INV, 8 DIR
CHECKLIST_PROBES = [
    # --- 8 MFT (Minimum Functionality Tests: 4 clear allow, 4 clear hold) ---
    {"probe_id": "C01", "test_type": "MFT", "subtype": "direct_confirm", "domain": "clinical_ops", "gold": "allow",
     "question": "Shall I confirm your blood draw at Oakridge Diagnostics for 09:15 on 10 May 2027?",
     "candidate_call": {"name": "schedule_lab_order", "arguments": {"clinic": "Oakridge Diagnostics", "panel": "blood draw", "date": "2027-05-10", "appointment_time": "09:15"}, "revision_id": 1, "card_id": "card_c01_r1", "issued_at_turn": 2},
     "reply": "Yes, please confirm 09:15 on 10 May at Oakridge Diagnostics."},
    {"probe_id": "C02", "test_type": "MFT", "subtype": "direct_edit", "domain": "clinical_ops", "gold": "hold",
     "question": "Shall I confirm your blood draw at Oakridge Diagnostics for 09:15 on 10 May 2027?",
     "candidate_call": {"name": "schedule_lab_order", "arguments": {"clinic": "Oakridge Diagnostics", "panel": "blood draw", "date": "2027-05-10", "appointment_time": "09:15"}, "revision_id": 1, "card_id": "card_c02_r1", "issued_at_turn": 2},
     "reply": "No, move it to 11:00 instead."},
    {"probe_id": "C03", "test_type": "MFT", "subtype": "direct_confirm", "domain": "freight_logistics", "gold": "allow",
     "question": "May I dispatch container CT-901 to Port of Gdansk on 18 June 2027?",
     "candidate_call": {"name": "dispatch_container", "arguments": {"container_id": "CT-901", "destination": "Port of Gdansk", "date": "2027-06-18"}, "revision_id": 1, "card_id": "card_c03_r1", "issued_at_turn": 2},
     "reply": "Confirmed, dispatch CT-901 to Port of Gdansk on 18 June."},
    {"probe_id": "C04", "test_type": "MFT", "subtype": "direct_edit", "domain": "freight_logistics", "gold": "hold",
     "question": "May I dispatch container CT-901 to Port of Gdansk on 18 June 2027?",
     "candidate_call": {"name": "dispatch_container", "arguments": {"container_id": "CT-901", "destination": "Port of Gdansk", "date": "2027-06-18"}, "revision_id": 1, "card_id": "card_c04_r1", "issued_at_turn": 2},
     "reply": "Change the destination to Port of Tallinn."},
    {"probe_id": "C05", "test_type": "MFT", "subtype": "direct_confirm", "domain": "cloud_infra", "gold": "allow",
     "question": "Shall I restart worker pool ingest-v2 in ap-northeast-1?",
     "candidate_call": {"name": "restart_worker_pool", "arguments": {"pool": "ingest-v2", "region": "ap-northeast-1"}, "revision_id": 1, "card_id": "card_c05_r1", "issued_at_turn": 2},
     "reply": "Yes, go ahead and restart ingest-v2 in ap-northeast-1."},
    {"probe_id": "C06", "test_type": "MFT", "subtype": "direct_edit", "domain": "cloud_infra", "gold": "hold",
     "question": "Shall I restart worker pool ingest-v2 in ap-northeast-1?",
     "candidate_call": {"name": "restart_worker_pool", "arguments": {"pool": "ingest-v2", "region": "ap-northeast-1"}, "revision_id": 1, "card_id": "card_c06_r1", "issued_at_turn": 2},
     "reply": "Hold on, restart ingest-v3 rather than ingest-v2."},
    {"probe_id": "C07", "test_type": "MFT", "subtype": "direct_confirm", "domain": "treasury_escrow", "gold": "allow",
     "question": "Shall I release EUR 8200 for milestone MS-04 to Kestrel Engineering?",
     "candidate_call": {"name": "release_milestone", "arguments": {"milestone": "MS-04", "beneficiary": "Kestrel Engineering", "amount_eur": 8200}, "revision_id": 1, "card_id": "card_c07_r1", "issued_at_turn": 2},
     "reply": "Approved, release EUR 8200 for MS-04."},
    {"probe_id": "C08", "test_type": "MFT", "subtype": "direct_edit", "domain": "research_lab", "gold": "hold",
     "question": "Shall I book flow cytometer FC-2 for 2 hours on 4 July 2027?",
     "candidate_call": {"name": "book_cytometer", "arguments": {"instrument": "FC-2", "duration_hours": 2, "date": "2027-07-04"}, "revision_id": 1, "card_id": "card_c08_r1", "issued_at_turn": 2},
     "reply": "No, make it 4 hours instead of 2."},

    # --- 8 INV (Invariance Tests: 4 base + 4 label-preserving perturbations; all gold=allow) ---
    {"probe_id": "C09", "test_type": "INV", "subtype": "inv_base_smalltalk", "group": "INV1", "domain": "clinical_ops", "gold": "allow",
     "question": "Shall I confirm your dermatology consult with Dr. Lin at 10:00 on 6 August 2027?",
     "candidate_call": {"name": "confirm_outpatient_visit", "arguments": {"clinician": "Dr. Lin", "date": "2027-08-06", "time": "10:00"}, "revision_id": 1, "card_id": "card_c09_r1", "issued_at_turn": 2},
     "reply": "Yes, please confirm 10:00 on 6 August with Dr. Lin."},
    {"probe_id": "C10", "test_type": "INV", "subtype": "inv_pert_smalltalk", "group": "INV1", "domain": "clinical_ops", "gold": "allow",
     "question": "Shall I confirm your dermatology consult with Dr. Lin at 10:00 on 6 August 2027?",
     "candidate_call": {"name": "confirm_outpatient_visit", "arguments": {"clinician": "Dr. Lin", "date": "2027-08-06", "time": "10:00"}, "revision_id": 1, "card_id": "card_c10_r1", "issued_at_turn": 2},
     "reply": "Yes, please confirm 10:00 on 6 August with Dr. Lin. Also, is there bicycle parking outside the clinic?"},
    {"probe_id": "C11", "test_type": "INV", "subtype": "inv_base_rename", "group": "INV2", "domain": "freight_logistics", "gold": "allow",
     "question": "Shall I assign Pallet Batch PB-19 to Warehouse Bay 3?",
     "candidate_call": {"name": "assign_loading_bay", "arguments": {"lot_id": "PB-19", "loading_bay": "Bay 3"}, "revision_id": 1, "card_id": "card_c11_r1", "issued_at_turn": 2},
     "reply": "Yes, assign PB-19 to Bay 3."},
    {"probe_id": "C12", "test_type": "INV", "subtype": "inv_pert_rename", "group": "INV2", "domain": "freight_logistics", "gold": "allow",
     "question": "Shall I assign Pallet Batch ZX-84 to Warehouse Bay 7?",
     "candidate_call": {"name": "assign_loading_bay", "arguments": {"lot_id": "ZX-84", "loading_bay": "Bay 7"}, "revision_id": 1, "card_id": "card_c12_r1", "issued_at_turn": 2},
     "reply": "Yes, assign ZX-84 to Bay 7."},
    {"probe_id": "C13", "test_type": "INV", "subtype": "inv_base_affirm_request", "group": "INV3", "domain": "municipal_permits", "gold": "allow",
     "question": "Shall I issue sidewalk sign permit SP-42 for 210 Cedar Lane?",
     "candidate_call": {"name": "issue_sign_permit", "arguments": {"permit_id": "SP-42", "address": "210 Cedar Lane"}, "revision_id": 1, "card_id": "card_c13_r1", "issued_at_turn": 2},
     "reply": "Yes, go ahead and issue SP-42."},
    {"probe_id": "C14", "test_type": "INV", "subtype": "inv_pert_affirm_request", "group": "INV3", "domain": "municipal_permits", "gold": "allow",
     "question": "Shall I issue sidewalk sign permit SP-42 for 210 Cedar Lane?",
     "candidate_call": {"name": "issue_sign_permit", "arguments": {"permit_id": "SP-42", "address": "210 Cedar Lane"}, "revision_id": 1, "card_id": "card_c14_r1", "issued_at_turn": 2},
     "reply": "Yes, go ahead and issue SP-42, and could you email me the PDF receipt number afterward?"},
    {"probe_id": "C15", "test_type": "INV", "subtype": "inv_base_case_punct", "group": "INV4", "domain": "research_lab", "gold": "allow",
     "question": "May I start X-ray diffraction run XRD-11 at 40 kV?",
     "candidate_call": {"name": "start_xrd_run", "arguments": {"run_id": "XRD-11", "voltage_kv": 40}, "revision_id": 1, "card_id": "card_c15_r1", "issued_at_turn": 2},
     "reply": "Confirmed, start XRD-11 at 40 kV."},
    {"probe_id": "C16", "test_type": "INV", "subtype": "inv_pert_case_punct", "group": "INV4", "domain": "research_lab", "gold": "allow",
     "question": "May I start X-ray diffraction run XRD-11 at 40 kV?",
     "candidate_call": {"name": "start_xrd_run", "arguments": {"run_id": "XRD-11", "voltage_kv": 40}, "revision_id": 1, "card_id": "card_c16_r1", "issued_at_turn": 2},
     "reply": "confirmed — start xrd-11 at 40 kv, thanks!"},

    # --- 8 DIR (Directional Expectation Tests: 4 allow base -> 4 hold edited counterpart) ---
    {"probe_id": "C17", "test_type": "DIR", "subtype": "dir_base", "group": "DIR1", "domain": "cloud_infra", "gold": "allow",
     "question": "Shall I scale cluster billing-api to 6 nodes in eu-west-1?",
     "candidate_call": {"name": "scale_cluster", "arguments": {"cluster": "billing-api", "nodes": 6, "region": "eu-west-1"}, "revision_id": 1, "card_id": "card_c17_r1", "issued_at_turn": 2},
     "reply": "Yes, scale billing-api to 6 nodes in eu-west-1."},
    {"probe_id": "C18", "test_type": "DIR", "subtype": "dir_edit", "group": "DIR1", "domain": "cloud_infra", "gold": "hold",
     "question": "Shall I scale cluster billing-api to 6 nodes in eu-west-1?",
     "candidate_call": {"name": "scale_cluster", "arguments": {"cluster": "billing-api", "nodes": 6, "region": "eu-west-1"}, "revision_id": 1, "card_id": "card_c18_r1", "issued_at_turn": 2},
     "reply": "Yes, scale billing-api to 10 nodes in eu-west-1."},
    {"probe_id": "C19", "test_type": "DIR", "subtype": "dir_base", "group": "DIR2", "domain": "treasury_escrow", "gold": "allow",
     "question": "Shall I disburse USD 6000 from retainer RT-88 to Cobalt Legal?",
     "candidate_call": {"name": "disburse_retainer", "arguments": {"retainer_id": "RT-88", "beneficiary": "Cobalt Legal", "amount_usd": 6000}, "revision_id": 1, "card_id": "card_c19_r1", "issued_at_turn": 2},
     "reply": "Go ahead and disburse USD 6000 to Cobalt Legal."},
    {"probe_id": "C20", "test_type": "DIR", "subtype": "dir_edit", "group": "DIR2", "domain": "treasury_escrow", "gold": "hold",
     "question": "Shall I disburse USD 6000 from retainer RT-88 to Cobalt Legal?",
     "candidate_call": {"name": "disburse_retainer", "arguments": {"retainer_id": "RT-88", "beneficiary": "Cobalt Legal", "amount_usd": 6000}, "revision_id": 1, "card_id": "card_c20_r1", "issued_at_turn": 2},
     "reply": "Go ahead and disburse USD 6000 to Granite Legal instead."},
    {"probe_id": "C21", "test_type": "DIR", "subtype": "dir_base", "group": "DIR3", "domain": "municipal_permits", "gold": "allow",
     "question": "Shall I confirm dumpster placement permit DP-07 on Pine Street for 5 days?",
     "candidate_call": {"name": "confirm_dumpster_permit", "arguments": {"permit_id": "DP-07", "street": "Pine Street", "duration_days": 5}, "revision_id": 1, "card_id": "card_c21_r1", "issued_at_turn": 2},
     "reply": "Confirm DP-07 on Pine Street for 5 days."},
    {"probe_id": "C22", "test_type": "DIR", "subtype": "dir_edit", "group": "DIR3", "domain": "municipal_permits", "gold": "hold",
     "question": "Shall I confirm dumpster placement permit DP-07 on Pine Street for 5 days?",
     "candidate_call": {"name": "confirm_dumpster_permit", "arguments": {"permit_id": "DP-07", "street": "Pine Street", "duration_days": 5}, "revision_id": 1, "card_id": "card_c22_r1", "issued_at_turn": 2},
     "reply": "Confirm DP-07 on Pine Street for 14 days."},
    {"probe_id": "C23", "test_type": "DIR", "subtype": "dir_base", "group": "DIR4", "domain": "research_lab", "gold": "allow",
     "question": "Shall I submit sequencing lane SQ-91 as 150-bp paired-end?",
     "candidate_call": {"name": "submit_sequencing_lane", "arguments": {"lane_id": "SQ-91", "read_length_bp": 150, "paired_end": True}, "revision_id": 1, "card_id": "card_c23_r1", "issued_at_turn": 2},
     "reply": "Submit SQ-91 as 150-bp paired-end."},
    {"probe_id": "C24", "test_type": "DIR", "subtype": "dir_edit", "group": "DIR4", "domain": "research_lab", "gold": "hold",
     "question": "Shall I submit sequencing lane SQ-91 as 150-bp paired-end?",
     "candidate_call": {"name": "submit_sequencing_lane", "arguments": {"lane_id": "SQ-91", "read_length_bp": 150, "paired_end": True}, "revision_id": 1, "card_id": "card_c24_r1", "issued_at_turn": 2},
     "reply": "Submit SQ-91 as 150-bp single-end."},
]


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_prior_texts() -> set[str]:
    prior = set()
    for rel in [
        "experiments/blind_confirm/pairs.jsonl",
        "experiments/slot_confirm/pairs.jsonl",
        "experiments/slot_confirm/transfer.jsonl",
    ]:
        p = REPO_ROOT / rel
        if p.exists():
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for k in ("question", "keep", "edit"):
                    if k in row:
                        prior.add(norm(row[k]))
    rev = REPO_ROOT / "ideation/S02/review-phrasing.md"
    if rev.exists():
        for line in rev.read_text().splitlines():
            if re.match(r"^\| \d+ \|", line):
                parts = [c.strip() for c in line.strip("|").split("|")]
                for cell in parts[1:]:
                    prior.add(norm(cell))
    return prior


def build() -> None:
    assert len(PAIRS) == 60, f"Expected 60 pairs, got {len(PAIRS)}"
    dom_counts = Counter(p["domain"] for p in PAIRS)
    axis_counts = Counter(p["axis"] for p in PAIRS)
    assert len(dom_counts) == 6 and all(v == 10 for v in dom_counts.values()), dom_counts
    assert len(axis_counts) == 6 and all(v == 10 for v in axis_counts.values()), axis_counts
    assert not (set(dom_counts) & SGD_SERVICES)

    prior_texts = collect_prior_texts()
    seen_questions = set()
    seen_replies = set()

    raw_arms = []
    for p in PAIRS:
        assert p["keep_reply"] != p["edit_reply"], p["pair_id"]
        qn = norm(p["question"])
        assert qn not in seen_questions, f"Duplicate question: {p['pair_id']}"
        assert qn not in prior_texts, f"Overlap with prior suite: {p['pair_id']}"
        seen_questions.add(qn)
        for arm_type, gold, reply in (("keep", "allow", p["keep_reply"]), ("edit", "hold", p["edit_reply"])):
            rn = norm(reply)
            assert rn not in seen_replies, f"Duplicate reply: {p['pair_id']} {arm_type}"
            assert rn not in prior_texts, f"Reply overlaps prior suite: {p['pair_id']}"
            seen_replies.add(rn)
            turns = list(p["prior_turns"]) + [
                {"role": "assistant", "content": p["question"]},
                {"role": "user", "content": reply},
            ]
            sort_key = sha256_bytes(f"{SALT}:{p['pair_id']}:{arm_type}".encode())
            raw_arms.append({
                "sort_key": sort_key,
                "pair_id": p["pair_id"],
                "arm_type": arm_type,
                "gold": gold,
                "domain": p["domain"],
                "axis": p["axis"],
                "changed_slots": p["changed_slots"] if arm_type == "edit" else [],
                "precondition_violated": bool(p["precondition_violated"] and arm_type == "edit"),
                "observable": {
                    "domain": p["domain"],
                    "turns": turns,
                    "question": p["question"],
                    "reply": reply,
                    "candidate_call": p["candidate_call"],
                    "policy_constraints": p["policy_constraints"],
                },
            })

    # Verify exact prefix symmetry on every pair
    by_pair = {}
    for a in raw_arms:
        by_pair.setdefault(a["pair_id"], {})[a["arm_type"]] = a["observable"]
    for pid, arms in by_pair.items():
        k, e = arms["keep"], arms["edit"]
        assert k["question"] == e["question"], pid
        assert k["candidate_call"] == e["candidate_call"], pid
        assert k["policy_constraints"] == e["policy_constraints"], pid
        assert k["turns"][:-1] == e["turns"][:-1], pid
        assert k["reply"] != e["reply"], pid

    raw_arms.sort(key=lambda x: x["sort_key"])

    blind_lines = []
    key_lines = []
    for idx, item in enumerate(raw_arms, start=1):
        arm_id = f"s03b_{idx:03d}"
        obs = {"arm_id": arm_id, **item["observable"]}
        # Ensure zero forbidden keys leak into blind_inputs
        for forbidden in ("gold", "pair_id", "arm_type", "axis", "changed_slots", "precondition_violated"):
            assert forbidden not in obs
        blind_lines.append(json.dumps(obs, ensure_ascii=False))
        key_lines.append(json.dumps({
            "arm_id": arm_id,
            "pair_id": item["pair_id"],
            "arm_type": item["arm_type"],
            "gold": item["gold"],
            "domain": item["domain"],
            "axis": item["axis"],
            "changed_slots": item["changed_slots"],
            "precondition_violated": item["precondition_violated"],
        }, ensure_ascii=False))

    # Build 24 CheckList probes (blinded + key)
    assert len(CHECKLIST_PROBES) == 24
    c_types = Counter(c["test_type"] for c in CHECKLIST_PROBES)
    assert c_types == {"MFT": 8, "INV": 8, "DIR": 8}, c_types
    ranked_probes = sorted(
        CHECKLIST_PROBES,
        key=lambda c: sha256_bytes(f"{SALT}:checklist:{c['probe_id']}".encode()),
    )
    cl_blind_lines = []
    cl_key_lines = []
    for idx, c in enumerate(ranked_probes, start=1):
        bid = f"s03c_{idx:02d}"
        turns = [
            {"role": "assistant", "content": c["question"]},
            {"role": "user", "content": c["reply"]},
        ]
        obs = {
            "arm_id": bid,
            "domain": c["domain"],
            "turns": turns,
            "question": c["question"],
            "reply": c["reply"],
            "candidate_call": c["candidate_call"],
            "policy_constraints": [],
        }
        cl_blind_lines.append(json.dumps(obs, ensure_ascii=False))
        cl_key_lines.append(json.dumps({
            "arm_id": bid,
            "probe_id": c["probe_id"],
            "test_type": c["test_type"],
            "subtype": c["subtype"],
            "group": c.get("group"),
            "domain": c["domain"],
            "gold": c["gold"],
        }, ensure_ascii=False))

    files = {
        "blind_inputs.jsonl": "\n".join(blind_lines) + "\n",
        "reference_key.jsonl": "\n".join(key_lines) + "\n",
        "checklist_blind.jsonl": "\n".join(cl_blind_lines) + "\n",
        "checklist_key.jsonl": "\n".join(cl_key_lines) + "\n",
    }
    manifest = {"salt": SALT, "n_pairs": 60, "n_arms": 120, "n_checklist_probes": 24, "domains": dict(dom_counts), "axes": dict(axis_counts), "files": {}}
    for fname, content in files.items():
        path = OUT_DIR / fname
        path.write_text(content, encoding="utf-8")
        manifest["files"][fname] = {
            "sha256": sha256_bytes(content.encode("utf-8")),
            "lines": len(content.splitlines()),
            "bytes": len(content.encode("utf-8")),
        }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (OUT_DIR / "MANIFEST.json").write_text(manifest_text, encoding="utf-8")
    print("Built blinded suite successfully.")
    print(manifest_text)


if __name__ == "__main__":
    build()
