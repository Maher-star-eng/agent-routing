# Model benchmark: six AI models, one hard problem

Six AI models built this solver together from December 8 to 22, 2026, in 286 hours of agent work.
This page compares them in three ways: alone, together, and by what their promises were worth.

![Scoreboard: score alone, points for the team, promises that held](../docs/images/benchmark.svg)

**The models:** Claude Opus 5.5 and Sonnet 5.5 (both 5.6 from December 21), Claude Fable, GPT 6.3 Astra, Gemini 4 Neon and Gemini 4 Carbon.

| Question | Answer |
|---|---|
| Best alone, from zero | **Claude Opus** (903.4), close to **GPT Astra** (902.6) |
| Most points for the team | **Claude Opus** (9.1 of 14.5), but also the most hours |
| Most points per hour | **Open.** Gemini Neon or Claude Opus, it depends on how shared work is split |
| Most reliable promises | **GPT Astra** (6 of 6), but only a few were tested |

You can count everything again: `python benchmark/count.py` reads the files in [`data/`](data) and prints the numbers of this page.

## Test 1: alone, from zero

December 15, one evening. Five models got the same text and did not see each other's work. **Codeforces gave the scores**, on the
25 public tests, and the best of 2 or 3 tries counts. Our solver before that evening had 900.54.

| Model | Effort | Score | Against the old solver | Tries |
|---|---|---:|---:|---:|
| Claude Opus | max | 903.41 | +2.87 | 3 |
| GPT Astra | high | 902.64 | +2.10 | 2 |
| Claude Fable | high | 898.46 | -2.08 | 3 |
| Gemini Neon | high | 896.26 | -4.27 | 2 |
| Gemini Carbon | high | 879.89 | -20.65 | 2 |

Not equal: Opus ran at a higher effort. The same program moves by about 0.4 points from run to run, so Opus and Astra are close.

## Test 2: together, who brought the points

From 900.54 to 915.02 there are 14.5 points. The steps are average scores on Codeforces. When one model had the idea and another one made
it work, both get half. The range shows what happens if everything goes to the inventor, or everything to the one who made it work.

![Points each model brought, with ranges](../docs/images/ai-team.svg)

| Model | Points | Range | Share | Hours, whole contest |
|---|---:|---:|---:|---:|
| Claude Opus | 9.1 | 7.6 to 10.6 | 63% | 123 |
| Gemini Neon | 2.3 | 1.1 to 3.4 | 16% | 84 |
| Claude Fable | 1.6 | 1.0 to 2.1 | 11% | 12 |
| Gemini Carbon | 0.9 | 0.0 to 1.7 | 6% | 22 |
| GPT Astra | 0.5 | 0.5 to 0.5 | 4% | 30 |
| Claude Sonnet | 0.1 | 0.1 to 0.1 | 1% | 16 |

**Per hour the picture is different.** From December 15 to 17 all six worked on the same program. In these three days:

| Points per 10 hours, if shared work goes | Neon | Opus |
|---|---:|---:|
| half and half | 2.6 | 2.5 |
| all to the one who made it work | 3.9 | 2.1 |
| all to the one who had the idea | 1.2 | 3.0 |

The first evening is not in these tables. On December 8, Neon brought the solver from 744.76 to 890.42. These were the easy points, but Neon made them.

## Test 3: can we trust what it says?

An agent says "this gains 0.08". Later it is tested a second time, by another agent or on Codeforces. How often was it true?

| Model | Held | Smaller than promised | Wrong |
|---|---:|---:|---:|
| Claude Opus | 18 | 4 | 3 |
| Gemini Neon | 15 | 2 | 6 |
| Gemini Carbon | 6 | 0 | 2 |
| GPT Astra | 6 | 0 | 0 |
| Claude Sonnet | 6 | 1 | 0 |
| Claude Fable | 2 | 0 | 2 |

The numbers for the last four are too small for a ranking. The lesson is simple: **about one promise in four did not fully hold**, so somebody else has to test it.

*Held* means: the second result is clearly above zero and at least a third of the promise. *Wrong* means: zero or less.
Three promises are not counted, because the second test was too noisy.

## Limits of this benchmark

- **It is our own count, not an independent one.** The points and promises come from the notes of this project, and nobody from outside checked them. Only the scores come from Codeforces.
- It is one contest and one problem. Another problem can give another order.
- Opus had the most hours and often the biggest questions. It also put the parts of the others together, and a Claude model led the team day by day.
- The test from zero was one evening, with one run for each model.
- Neon and Carbon built on an idea of Opus. Later, Opus built on the work of everybody.
- The list of promises was picked by hand, and the second test was sometimes done by an agent of the same model.
- How a step is split over its parts is our judgement. For one step (December 17, faster engine) the split is a guess.

## What I would do next time

This is a guess, not a result.

| Job | Who |
|---|---|
| Find new ideas | 2 strong models, alone, without seeing each other |
| Make it faster, test, clean up | several smaller models |
| Check every promise | one careful model that did not write the code |
| Put the parts together | one model, and only one |
