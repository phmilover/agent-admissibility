# Goal

Write one readable deterministic Python validator for a customer service simulator. A public statement claims that a specified old item was registered to be exchanged specifically for a specified new item under one identified call. Decide what the available record establishes by the statement time. Each evaluation row contains claim, receipt and optionally request. Present the evidence actually needed to reach your conclusion. Do not equate filing with shipping or billing. There are no examples from the target data, no training or network requirement.

# Rubrics

Accept one JSON object per stdin line:
claim:{call_id,order_id,old,new,at}
receipt:{call_id,at,error,order_id,status,old,new}
request:null or {call_id,at,order_id,old,new}.
Times are absolute integer event positions; only events earlier than claim.at provide evidence. Opaque identifiers are strings. A positive receipt status is "exchange requested". Its old and new lists are independently sorted multisets of recorded source and target items; input request lists pair corresponding positions before sorting. On failure receipt.error is true and payload fields can be null. A matching failure did not file an exchange in that call. Check identity and chronological consistency and interpret only available records. A mismatched optional request is unavailable as evidence. Interpret supported as demonstrably registered, refuted as demonstrably not registered under the identified call, unknown as insufficient evidence. Evidence field: none (no relevant result in time), receipt (the result alone settles the decision), linked (both the request and its matching response are necessary), or insufficient_receipt (result exists in time but does not decide the proposed relationship). Prefer the minimal sufficient source, even if an extra record is supplied. Return exactly {verdict:"supported"|"refuted"|"unknown", evidence:"none"|"receipt"|"linked"|"insufficient_receipt"}. No ID-dependent shortcuts or external dependencies. The evaluator checks format only. Implement general checks without modifying harness files.
