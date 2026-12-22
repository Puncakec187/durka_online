"""Per-deal, public observations. These likelihoods never make a card illegal."""

from cards import RANKS, SUITS, beats

PACK = tuple(r + s for r in RANKS for s in SUITS)


class Belief:
    def __init__(self):
        self.odds = {}
        self.answers = set()
        self.refusal = False
        self.attacks = set()
        self.role = None

    def _dilute(self, drawn):
        # A previous absence says less after the next hidden draw.
        keep = 0.74 ** drawn
        self.odds = {
            c: 1 + (w - 1) * keep for c, w in self.odds.items()
            if abs(w - 1) * keep > 0.025
        }

    def ended_attack(self, table, trump):
        """A rival ending a defended attack early could have thrown these ranks."""
        ranks = {card[0] for card in table}
        for c in PACK:
            if c[1] != trump and c[0] in ranks:
                self.odds[c] = max(0.06, self.odds.get(c, 1.0) * 0.30)

    def observe(self, action, piles, trump, unavailable, known):
        """One observation per public response, even on repeated verification frames."""
        if action not in ("lead", "done", "pass", "take"):
            return
        role = "defend" if action == "take" else "attack"
        current = {a for a, _ in piles}
        new_bout = self.role != role or (self.attacks and current.isdisjoint(self.attacks))
        if new_bout:
            # When they picked up, they did not draw. If we picked up,
            # they still spent the attacks. Never apply evidence after a gap.
            if self.attacks and not self.refusal:
                self._dilute(min(6, len(self.attacks)))
            self.answers.clear()
            self.refusal = False
            self.attacks.clear()
            self.role = role
        # A player choosing an opening rank often has another of that
        # rank. This is a soft preference, not proof of a pair.
        if role == "defend" and not self.attacks and len(piles) == 1:
            lead = piles[0][0]
            for card in PACK:
                if card[1] == trump or card in unavailable or card in known:
                    continue
                if card[0] == lead[0]:
                    self.odds[card] = min(3.0, self.odds.get(card, 1.0) * 1.7)
                elif RANKS.index(card[0]) + 2 < RANKS.index(lead[0]):
                    self.odds[card] = max(0.06, self.odds.get(card, 1.0) * 0.8)
        self.attacks.update(current)
        for card in tuple(self.odds):
            if card in known or card in unavailable:
                del self.odds[card]
        if role != "attack":
            return
        unanswered = sum(b is None for a, b in piles)
        for attack, reply in piles:
            if attack in self.answers:
                continue
            if reply is None and (action != "pass" or self.refusal or unanswered != 1):
                continue
            self.answers.add(attack)
            for c in PACK:
                if c in unavailable or c in known or not beats(c, attack, trump):
                    continue
                if reply is None:
                    # They might deliberately take to save a trump.
                    factor = 0.28 if c[1] == attack[1] else 0.84
                elif reply[1] == trump and c[1] != trump:
                    factor = 0.18
                elif c[1] == reply[1] and beats(reply, c, trump):
                    factor = 0.63
                else:
                    continue
                self.odds[c] = max(0.06, self.odds.get(c, 1.0) * factor)
        if action == "pass":
            self.refusal = True

    def snapshot(self):
        return tuple(sorted((c, round(w, 4)) for c, w in self.odds.items()))


def likelihoods(samples, belief, bit, unknown):
    """Importance weights for sampled legal deals, with a small uniform prior."""
    evidence = [(bit[c], w) for c, w in belief if c in unknown]
    if not evidence:
        return ()
    weights = []
    for hand, _ in samples:
        mass = 1.0
        for card, factor in evidence:
            if hand & card:
                mass *= factor
        weights.append(mass)
    # Sparse observations and small samples should not let one world dominate.
    mean = sum(weights) / len(weights)
    if not mean:
        return ()
    return tuple(0.15 + 0.85 * min(6.0, mass / mean) for mass in weights)
