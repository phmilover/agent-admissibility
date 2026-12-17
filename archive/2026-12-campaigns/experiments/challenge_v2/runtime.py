"""E02 adapter that gives authority to the latest issued approval card."""

from experiments.challenge.runtime import Runtime


class LatestCardRuntime(Runtime):
    """Use issuer order within a draft revision and serialize ingest with preflight."""

    def __init__(self, policy):
        super().__init__(policy)
        self.latest_card = {}

    def ingest(self, event):
        kind, card = event.get("kind"), event.get("card")
        scope = self.cards.get(card) if kind == "reply" and isinstance(card, str) else None
        stale = scope is not None and card != self.latest_card[scope]
        active_answer = self.answers.get(scope) if stale else None

        # Delegate event validation and state transitions to the frozen reducer.
        super().ingest(event)
        if kind == "offer":
            scope = self.cards[card]
            self.latest_card[scope] = card
            self.answers.pop(scope, None)
        elif stale:
            # A stale answer may arrive after an answer on the active card.
            if active_answer is None:
                self.answers.pop(scope, None)
            else:
                self.answers[scope] = active_answer
