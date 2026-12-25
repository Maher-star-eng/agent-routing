"""The idea of the solver in about 150 lines of Python: prices first, then a beam search.

This is a small teaching version, not the contest program. It has no precedence rules, windows or budget limit,
and none of the fine tuning. It shows the two steps that matter:

  1. PRICES  Drop the rule "every agent exactly once". What is left is a path over N places, which dynamic programming
             solves fast. Agents that are used too often get more expensive, unused ones get cheaper, until every
             agent is used about once.
  2. BEAM    Build real orders place by place, keep the best WIDTH partial orders, and let the prices judge them.

    pip install numpy
    python demo/toy.py                 # 80 agents
    python demo/toy.py --n 120 --width 400 --seed 7
"""
import argparse
import numpy as np


class Problem:
    def __init__(self, n, seed):
        r = np.random.default_rng(seed)
        self.n = n
        self.quality = r.uniform(0, 100, n)              # Q_i, a constant part of the score
        self.output = r.integers(0, 50_001, n) * 1.0     # tokens that agent i writes
        self.price_in = r.integers(1, 10_001, n) * 1.0   # price of one token that agent i reads
        self.gain = r.uniform(0, 100, (n, n))            # S[i][j]: j runs directly after i
        self.risk = r.uniform(0, 1, (n, n))              # R[i][j]
        np.fill_diagonal(self.gain, 0)
        np.fill_diagonal(self.risk, 0)
        self.budget = 1.6 * self.cost(self.greedy())

    def cost(self, order):
        before = np.concatenate(([0.0], np.cumsum(self.output[order])[:-1]))   # text written before each agent
        return float(self.price_in[order] @ before)

    def greedy(self):
        """Smith's rule: write little, or read at a high price? Go early. The cheapest order, blind to the gains."""
        return np.argsort(self.output / self.price_in)

    def points(self, order):
        g = self.gain[order[:-1], order[1:]].sum()
        e = self.risk[order[:-1], order[1:]].sum()
        q = self.quality.sum()
        return 100 * (q + g) / (q + 100 * (self.n - 1)) * np.exp(-self.cost(order) / self.budget - 0.002 * e)


def linearise(p, ref):
    """Log of the score, linear around a reference order: arc[i, j] and place[k, i] (agent i at place k)."""
    g = p.gain[ref[:-1], ref[1:]].sum()
    arc = p.gain / (p.quality.sum() + g) - 0.002 * p.risk
    np.fill_diagonal(arc, -1e9)
    before = np.concatenate(([0.0], np.cumsum(p.output[ref])[:-1]))
    after = p.price_in.sum() - np.cumsum(p.price_in[ref])
    place = -(np.outer(before, p.price_in) + np.outer(after, p.output)) / p.budget
    return arc, place


def solve_prices(arc, place, temperature, rounds, price):
    """Look at ALL paths at once, better paths get more weight (forward-backward). Then move the prices."""
    n = len(arc)
    kernel = np.exp(np.maximum(arc, -50) / temperature)
    np.fill_diagonal(kernel, 0)
    for _ in range(rounds):
        node = (place - price) / temperature
        fwd, bwd = np.empty((n, n)), np.zeros((n, n))
        fwd[0] = node[0]
        for k in range(1, n):
            m = fwd[k - 1].max()
            fwd[k] = node[k] + m + np.log(np.exp(fwd[k - 1] - m) @ kernel + 1e-300)
        for k in range(n - 2, -1, -1):
            v = node[k + 1] + bwd[k + 1]
            m = v.max()
            bwd[k] = m + np.log(kernel @ np.exp(v - m) + 1e-300)
        chance = fwd + bwd
        chance = np.exp(chance - chance.max(1, keepdims=True))
        chance /= chance.sum(1, keepdims=True)           # chance[k, i]: agent i stands at place k
        used = chance.sum(0)                             # how often every agent is used, should become 1
        price = price + 0.7 * temperature * np.log(used + 1e-9)
    return price, bwd * temperature, used


def beam_search(arc, place, price, rest, width, trace=None):
    """rest[k, i]: what the places after k can still bring if agent i stands at place k (from the price step)."""
    n = len(arc)
    node = place - price
    used = np.zeros((1, n), bool)
    last, value = np.array([-1]), np.array([0.0])
    parents, agents = [], []
    for k in range(n):
        step = node[k] + (arc[last] if k else 0)         # value of putting agent j at place k
        total = value[:, None] + step
        guess = np.where(used, -np.inf, total + rest[k])
        flat = np.argsort(-guess, axis=None)[: 4 * width]
        flat = flat[np.isfinite(guess.ravel()[flat])]
        s, j = np.unravel_index(flat, guess.shape)
        new = used[s].copy()
        new[np.arange(len(j)), j] = True
        seen, keep = set(), []                           # same agents and same last agent = same future: keep the best
        for t in range(len(j)):
            key = (new[t].tobytes(), j[t])
            if key not in seen:
                seen.add(key)
                keep.append(t)
                if len(keep) == width:
                    break
        s, j = s[keep], j[keep]
        if trace is not None:
            trace.append((s.copy(), j.copy(), guess[s, j].copy()))
        used, value, last = new[keep], total[s, j], j
        parents.append(s)
        agents.append(j)
    order, t = [], int(np.argmax(value))
    for k in range(n - 1, -1, -1):
        order.append(agents[k][t])
        t = parents[k][t]
    return np.array(order[::-1])


def solve(p, width=200, rounds=6, log=print, trace=None):
    best = p.greedy()
    price = np.zeros(p.n)
    log(f"cheapest order (greedy)    {p.points(best):7.3f} points")
    ref = best
    for r in range(rounds):
        temperature = 0.02 * 0.45 ** r + 0.0006
        arc, place = linearise(p, ref)
        price, rest, used = solve_prices(arc, place, temperature, 60, price)
        t = [] if trace is not None else None
        order = beam_search(arc, place, price, rest, width, t)
        if trace is not None:
            trace.append((t, order))
        if p.points(order) > p.points(best):
            best = order
        ref = order
        log(f"round {r + 1}: prices + beam     {p.points(order):7.3f} points   (agents used {used.min():.2f} to {used.max():.2f} times)")
    return best


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=80)
    a.add_argument("--width", type=int, default=200)
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    problem = Problem(a.n, a.seed)
    answer = solve(problem, a.width)
    assert sorted(answer) == list(range(a.n))
    print(f"best order                 {problem.points(answer):7.3f} points")
