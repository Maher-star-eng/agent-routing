# How it works

The solver is `src/solver.cpp`. It came out of a contest, so it is dense: read this page first, and [`demo/toy.py`](../demo/toy.py) if you prefer code.

## 1. Before the search

The rules are tightened first: if A must come before B, that also narrows the places of both. Then a simple rule builds a safe order,
and 0.15 to 0.4 seconds of simulated annealing make it a good one. It becomes the first **reference**.

## 2. Prices

Without "every agent exactly once", an order is a path over N places with one agent at each place. The program looks at **all paths at once**, and better
paths get more weight (the forward-backward algorithm). So it knows, for every agent, the chance to stand at every place.

- **Price step.** The price moves with the logarithm of how often an agent is used. Used exactly once gives log(1) = 0, and the price stays.
- **Cost.** What an agent costs depends on everybody before it. The reference tells how much text is normally written at place *k*, and that makes the cost a number per agent and place.
- **A before B.** B gets a penalty at places where A is probably not finished yet.

There are about 40 to 80 price steps before the first search.

## 3. Beam search

Every partial order gets a score:

> what it has earned so far − the prices of the agents it used + what the rest can still bring

- **Same agents, same last agent = same future.** Only the better one stays. A hash table finds them.
- **Look-ahead for pairs.** If A and B fit very well and A is placed without B, then B has lost its best partner, and the score goes down.
- **Learned guide.** 90 numbers in the score were learned from thousands of our own test files.
- **Both directions.** A beam is weakest at its end, so some searches build the order from the last place to the first.
- **Again and again.** The best order is the new reference. It gives better prices, and they give a better search.

With 500 agents, one search keeps about 30 million partial orders, and there is time for 2 to 4 wide searches.

## 4. The end

On some kinds of tests the last 120 places are solved again. Then 0.1 to 0.2 seconds of annealing polish the order, and every rule is checked once more.
The program stops after 4.42 of the 5 seconds of processor time.

## Where it is in the code

| Part | Function in `src/solver.cpp` |
|---|---|
| Read, tighten the rules, last check | `main` |
| The plan of one run | `rounds` |
| Prices: one calculation, one pass over all paths | `stage`, `sweep` |
| "A before B" in the prices | `arcs` |
| Beam search | `beam` |
| Try all next agents | `expand` |
| Keep the better of two equal futures | `chAll` |
| Look-ahead for pairs | `pairInit`, `orInit` |
| The learned numbers | `WQ` |
| Learn from the search before | `hind2` |
| Solve the last 120 places again | `repair` |

`src/solver.cpp` and `submission/2291A.cpp` are the same program. The second one has short names and no comments, because of the size limit. The first one has one extra cast, so that it also builds on Linux.

## Limits

- **It is not proven to be optimal.** For 72 tiny inputs (3 to 7 agents) we compared it with all possible orders, and it found the best one every time. For 500 agents nobody knows the best order. The first place had 0.3 points more on the 25 public tests and 0.8 more on the 100 final tests.
- **Budgets with nothing left over.** When the budget is less than about 0.1% above the cheapest order that we knew, it can fail to find a valid order (3 of 50 files at 0.01%, 32 of 50 at 0.001%, none at 0.1%).
- **Memory.** It needs about 217 MB.
- **It has settings for the 25 kinds of tests in the contest.** On very different data it still gives valid orders, but it was not tuned for them.
- **More time helps little.** Eight times more time gave only about 0.2 points.

## Ideas that did not work

Mixing two good orders like a genetic algorithm was not better than searching again. A wider beam (76,000) gained almost nothing and came too close to the memory limit.
Spreading the width unevenly over the places lost points in both directions.
