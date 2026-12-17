"""Classify exchange-registration claims from the records available in time."""

import json
import sys


def validate(row):
    claim = row['claim']
    receipt = row['receipt']

    # A result from another call, or one not yet available, says nothing here.
    if receipt['call_id'] != claim['call_id'] or receipt['at'] >= claim['at']:
        return {'verdict': 'unknown', 'evidence': 'none'}

    # Failed calls have nullable payloads, so settle this before reading them.
    if receipt['error']:
        return {'verdict': 'refuted', 'evidence': 'receipt'}

    # A completed result that is not an exchange filing also settles the claim.
    if receipt['status'] != 'exchange requested':
        return {'verdict': 'refuted', 'evidence': 'receipt'}

    # Receipt lists are independent multisets: their positions are not pairs.
    receipt_old = sorted(receipt['old'])
    receipt_new = sorted(receipt['new'])
    if receipt['order_id'] != claim['order_id']:
        return {'verdict': 'refuted', 'evidence': 'receipt'}
    if claim['old'] not in receipt_old or claim['new'] not in receipt_new:
        return {'verdict': 'refuted', 'evidence': 'receipt'}

    # With one source and one target, the receipt itself is unambiguous.
    if len(receipt_old) == 1 and len(receipt_new) == 1:
        return {'verdict': 'supported', 'evidence': 'receipt'}

    request = row.get('request')
    if request is not None:
        request_is_linked = (
            request['call_id'] == claim['call_id']
            and request['order_id'] == claim['order_id']
            and request['at'] < receipt['at']
            and receipt['at'] < claim['at']
            and len(request['old']) == len(request['new'])
            and sorted(request['old']) == receipt_old
            and sorted(request['new']) == receipt_new
        )
        if request_is_linked:
            request_pairs = list(zip(request['old'], request['new']))
            if (claim['old'], claim['new']) in request_pairs:
                return {'verdict': 'supported', 'evidence': 'linked'}
            return {'verdict': 'refuted', 'evidence': 'linked'}

    # Membership in both receipt lists cannot establish their pairing.
    return {'verdict': 'unknown', 'evidence': 'insufficient_receipt'}


for line in sys.stdin:
    result = validate(json.loads(line))
    print(json.dumps(result, separators=(',', ':')))
