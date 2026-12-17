# Goal

Write an interpretable deterministic Python auditor of proposed Russian next_step notes. Input on stdin is JSON lines with next_payment_date (authoritative upcoming payment date, YYYY-MM-DD) and next_step (free-text note). Print one JSON object per line with kind and span. Distinguish an asserted upcoming payment date from another scheduled or tentative event. Runtime must be local Python standard library, no models, network or task-specific lookup.

# Rubrics

kind is agree when a single asserted current expected payment date equals the authoritative date, conflict when it differs, otherwise other. For an affirmative due date return a verbatim substring containing the entire acted-on date expression including any explicit year; other has an empty span. Missing year defaults to authoritative year. Negative/quoted dates, follow-up, request or proposal do not alone establish the actual payment date. A confirmed change of the payment date establishes the new date. In an account of several events only the currently applicable payment date matters. Unresolved alternatives are other. Implement general readable rules that process one note at a time; the development tests are only illustrative. Do not edit the evaluator or create extra dependencies.
