"""Single-observer information set search for one public attack and its replies.

Each simulation draws a fresh legal deal. The tree branches only on public
actions, not on the hidden deal. At a rival node the possible actions depend
on the sampled hand; an action accrues availability only when legal there.
Refills are a chance boundary. The caller rolls out the following exchange.
"""
from bisect import bisect_right
from itertools import accumulate
from math import log, sqrt
from random import Random


class Node:
    __slots__ = ("children", "available", "visits", "total")

    def __init__(self):
        self.children = {}
        self.available = self.visits = 0
        self.total = 0.0


class Tree:
    def __init__(self, exploration):
        self.root = Node()
        self.exploration = exploration
        self.path = []
        self.current = None

    def begin(self, moves, priors):
        """UCB at the root, seeded by the paired rollout for each candidate."""
        self.path.clear()
        best = -float("inf")
        for move in moves:
            child = self.root.children.get(move)
            if child is None:
                child = self.root.children[move] = Node()
            child.available += 1
            if child.visits:
                bonus = self.exploration * sqrt(log(child.available) / child.visits)
                score = priors[move] + child.total / (child.visits + 8) + bonus
            else:
                score = float("inf")
            if score > best:
                best, choice = score, move
        self.current = self.root.children[choice]
        self.path.append(self.current)
        return choice

    def choose(self, cards, may_stop, preferred, sign):
        """Zero represents ending the attack or picking up on defence."""
        parent = self.current
        if parent is None:
            return preferred
        best = -float("inf")
        while cards or may_stop:
            if cards:
                move = cards & -cards
                cards ^= move
            else:
                move = 0
                may_stop = False
            edge = parent.children.get(move)
            if edge is None:
                edge = parent.children[move] = Node()
            edge.available += 1
            if edge.visits:
                score = sign * edge.total / edge.visits
                score += self.exploration * sqrt(log(edge.available) / edge.visits)
                if move == preferred:
                    score += self.exploration / (1 + edge.visits)
            else:
                score = float("inf") if move == preferred else 1e6
            if score > best:
                best, choice = score, move
        edge = parent.children[choice]
        self.path.append(edge)
        # Expand a single new edge, then use the rollout policy.
        self.current = edge if edge.visits else None
        return choice

    def backup(self, reward, baseline):
        # Paired correction at the root removes much of the variance due to
        # draw order. Descendants need the actual reward to compare replies.
        for i, edge in enumerate(self.path):
            edge.visits += 1
            edge.total += reward if i else reward - baseline


def refine(moves, deals, weights, values, priors, simulate, stock, budget):
    """Return scores for root actions only. All budgets count iterations."""
    if len(moves) < 2 or budget < len(moves):
        return priors
    actions = sorted(moves)
    rng = Random(5407)
    cumulative = list(accumulate(weights))
    step = cumulative[-1] / budget
    offset = rng.random()
    # Stratification avoids missing rare but important sampled hands.
    order = [bisect_right(cumulative, (i + offset) * step) for i in range(budget)]
    rng.shuffle(order)
    tree = Tree(5 if stock > 10 else 11 if stock > 4 else 19)
    for i in order:
        move = tree.begin(actions, priors)
        reward = simulate(move, *deals[i], tree)
        tree.backup(reward, values[move][i])
    return {
        move: max(-38.0, min(38.0, priors[move] + edge.total / (edge.visits + 32)))
        for move, edge in tree.root.children.items()
    }
