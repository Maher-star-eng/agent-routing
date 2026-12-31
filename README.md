![Banner: 500 agents. 5 seconds. One order.](docs/images/hero.png)

# Agent Routing

**Put up to 500 AI agents into the best working order, in 5 seconds.** A C++20 solver for the
*Multi-Agent Collaboration Routing* problem of the [ICPC 2026 Online Challenge 2, powered by Huawei](https://codeforces.com/contest/2291)
(December 8 to 22, 2026), built by a team of AI agents that I led.

| **Final place** | **9th of 7,341** |
|---|---|
| **Final score** | 3680.69 on 100 hidden tests, with a valid order on every one (first place: 3681.51). Prize winners are not announced yet |
| **Before the final** | 915.10 on 25 public tests, 24th place (first place: 915.41) |
| **Last big test** | 3,887 new files, **0 invalid answers** |
| **Limits** | 5 s, 256 MB, one file of at most 65,535 characters |

## The problem

The agents work one after the other, and every agent reads everything that was written before it. The order decides three things:

- **Gain:** some agents work very well directly after others.
- **Cost:** reading costs money, so agents that write a lot should come late.
- **Risk:** some neighbours are a bad idea.

```math
\text{points} = 100 \cdot \frac{Q+G}{U} \cdot e^{-\text{Cost}/B} \cdot e^{-0.002 E}
```

<sub>Q: quality of the agents, G: sum of the gains, U: the most that Q + G could be, B: budget, E: sum of the risks</sub>

There are strict rules too: who must come before whom, a first and a last allowed place for every agent, and a budget.
**One broken rule gives 0 points.** And 500 agents have about 10<sup>1134</sup> possible orders.

## The idea: let the agents pay

The hardest rule is "every agent exactly once". So we take it away. What is left is a simple path, and dynamic programming solves it fast.
But that path cheats: it uses the best agents again and again. So **every agent gets a price**. Used too often, it gets more expensive.
Never used, it gets cheaper. After some rounds, every agent is used about once.

![Three agents: without prices the best path uses A twice, with prices it uses every agent once](docs/images/prices.svg)

The prices do not change which real order is best, because every real order pays the same total. They only make cheating expensive.
(This is called *Lagrangian relaxation*.)

## The search: keep 61,000 orders alive

The prices almost give the answer, but not a real order. A **beam search** builds real orders place by place and keeps the best 61,000
at every place. The prices make the comparison fair: an order that uses a valuable agent early has to pay for it.

![A small beam search, place by place](docs/images/beam.svg)

This is a real run of the small version in [`demo/toy.py`](demo/toy.py). At place 9 the later winner was the *last* one that was kept.
A narrower search would have lost it.

```mermaid
flowchart LR
    A[Read input<br/>tighten the rules] --> B[Safe order<br/>short annealing]
    B --> C[Prices]
    C --> D[Wide beam search<br/>forwards or backwards]
    D -- best order becomes<br/>the new reference --> C
    D -- time is almost over --> E[Polish<br/>check every rule]
    E --> F[Print]
```

**What makes it fast:** AVX2 works on 32 small numbers at once, one partial order needs only 40 bytes, and two partial orders
with the same agents and the same last agent have the same future, so only the better one stays.

More in [How it works](docs/how-it-works.md), with the place of every part in the code.

## How the score grew

![Best public score by day](docs/images/score.svg)

The day with the new idea brought 9 points. All the small steps after December 17 together brought 0.7. We needed both.

On 25 test files of our own, built like the official ones:

| Method | Points |
|---|---:|
| Simplest rule: cheap agents first | 534 |
| Simulated annealing for the whole time | 905 |
| **Prices + beam search** | **915** |

## How it was built

I did not write this code by hand. I led more than ten AI agents (Claude, GPT and Gemini): I set the goals, put the team together and
decided what we submitted. AI tools were allowed by the rules of the challenge. What worked:

- **Compete first, then work together.** Five models solved the problem alone, then criticised each other. The price idea came out of that.
- **One good score proves nothing.** The same program gets 914.96 to 915.10, only by luck. A change had to win on new files, with the same time, by more than twice its uncertainty.
- **The author is not the judge.** Other agents repeated the tests. For the last versions, two independent judges both had to say yes.
- **Write down what failed,** so nobody tries it twice.

### Model benchmark: which AI model did what?

![Scoreboard: score alone, points for the team, promises that held](docs/images/benchmark.svg)

| Model | Its role | From zero, alone | Later: points it brought | Promises that held |
|---|---|---:|---:|---:|
| Claude Opus | the inventor | 903.4 | 9.1 | 18 of 25 |
| Gemini Neon | the hard worker | 896.3 | 2.3 | 15 of 23 |
| Claude Fable | one big hit | 898.5 | 1.6 | 2 of 4 |
| Gemini Carbon | weak start, one good part | 879.9 | 0.9 | 6 of 8 |
| GPT Astra | the careful judge | 902.6 | 0.5 | 6 of 6 |
| Claude Sonnet | the clean builder | did not take part | 0.1 | 6 of 7 |

**This is one contest, not a general ranking.** Claude Opus had the most hours (123 of 286) and more effort in the test from zero. Per hour of work,
the smaller Gemini Neon was level with Opus. The count is our own. All numbers, the rules, the limits and the data: [Model benchmark](benchmark/README.md).

## Try it

You need GCC 13 and a processor with AVX2.

```bash
g++ -O2 -std=c++20 -o solver src/solver.cpp
./solver < examples/three_agents.txt      # 1 2 3
python tools/bench.py                     # makes 6 test files, solves and checks them (about 40 s)
```

Or see the idea in about 150 lines of Python:

```bash
pip install numpy
python demo/toy.py       # cheapest order: 34.0 points, prices + beam: 46.6
```

| Path | What is there |
|---|---|
| [`src/solver.cpp`](src/solver.cpp) | The solver, readable form |
| [`submission/2291A.cpp`](submission/2291A.cpp) | The file as submitted, squeezed under the size limit. Builds with GCC on Windows, like on the judge |
| [`demo/toy.py`](demo/toy.py) | Small teaching version |
| [`tools/`](tools) | Test maker, checker, benchmark, and the scripts that draw the pictures |
| [`docs/how-it-works.md`](docs/how-it-works.md) | The method in detail, and its limits |
| [`benchmark/`](benchmark/README.md) | The model benchmark: six AI models compared, with the data and a script that counts it again |

## License

[MIT](LICENSE)
