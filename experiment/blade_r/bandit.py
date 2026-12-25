"""Streaming per-character bandit, Eqs. 20-21."""

import math
from collections import defaultdict


FAMILIES = ("invisible", "homoglyph", "bidi")

# Neither value is in the paper: open assumptions, revisited only if the
# reproduction gate fails (docs/02, assumptions table).
BETA = 1.0
TAU = 0.2


def family_arms(actions):
    """One bandit arm per edit family present in `actions`, in a fixed order.

    The paper's A(c) "contains the three transformation families" (Appendix B.1).
    Each family is one arm, so the reward decides between families and the
    number of variants in a family does not tilt the odds. The exact variant is
    drawn at random inside the chosen family.
    """
    present = {action[0] for action in actions}
    return [(family,) for family in FAMILIES if family in present]


def _action_name(action):
    kind = action[0]
    if len(action) == 1:
        return f"family:{kind}"
    if kind == "invisible":
        _kind, char, before = action
        side = "before" if before else "after"
        return f"insert_{side}:U+{ord(char):04X}"
    if kind == "homoglyph":
        return f"swap:U+{ord(action[1]):04X}"
    return "bidi"


class EditBandit:
    def __init__(self, rng, beta=BETA, tau=TAU):
        self.rng = rng
        self.beta = beta
        self.tau = tau
        self.N = defaultdict(int)
        self.Q = defaultdict(float)

    def choose(self, char, actions):
        total = sum(self.N[(char, action)] for action in actions)
        scores = []
        for action in actions:
            count = self.N[(char, action)]
            bonus = self.beta * math.sqrt(2 * math.log(total + 1) / (count + 1))
            scores.append(self.Q[(char, action)] + bonus)
        shifted = [score / self.tau for score in scores]
        peak = max(shifted)
        weights = [math.exp(score - peak) for score in shifted]
        scale = sum(weights)
        probabilities = [weight / scale for weight in weights]
        index = int(self.rng.choice(len(actions), p=probabilities))
        return actions[index]

    def update(self, char, action, reward):
        self.N[(char, action)] += 1
        self.Q[(char, action)] += (reward - self.Q[(char, action)]) / self.N[(char, action)]

    def state_dict(self):
        rows = []
        keys = set(self.N) | set(self.Q)
        for char, action in sorted(keys, key=lambda item: (item[0], _action_name(item[1]))):
            rows.append(
                {
                    "char": char,
                    "action": list(action),
                    "name": _action_name(action),
                    "n": self.N[(char, action)],
                    "q": self.Q[(char, action)],
                }
            )
        return {"beta": self.beta, "tau": self.tau, "rows": rows}

    def load_state(self, payload):
        self.N.clear()
        self.Q.clear()
        self.beta = payload.get("beta", self.beta)
        self.tau = payload.get("tau", self.tau)
        for row in payload.get("rows", []):
            action = tuple(row["action"])
            key = (row["char"], action)
            self.N[key] = row["n"]
            self.Q[key] = row["q"]
