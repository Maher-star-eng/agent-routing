"""Makes the drawings of the README and of the benchmark: python tools/figures/figures.py"""
import os
import sys
import hero   # run(): one real search of demo/toy.py

sys.path.insert(0, os.path.join(hero.ROOT, "benchmark"))
import count  # noqa: E402  the numbers of the model benchmark

OUT = os.path.join(hero.ROOT, "docs", "images")
BG, CARD, INK, SOFT, GRID, BLUE, AMBER, RED = "#0b1020", "#121a30", "#f3f6ff", "#aebbd6", "#26324f", "#6ea0ff", "#ffb020", "#ff7a6b"
EDGE = f'paint-order="stroke" stroke="{BG}" stroke-width="6" stroke-linejoin="round"'
FONT = "font-family=\"-apple-system,'Segoe UI',Inter,Helvetica,Arial,sans-serif\""


def save(name, w, h, title, body, style=""):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}" {FONT}>'
           f"<title>{title}</title><style>{style}</style><rect width='{w}' height='{h}' rx='14' fill='{BG}'/>{body}</svg>\n")
    open(os.path.join(OUT, name), "w", encoding="utf8", newline="\n").write(svg)


def text(x, y, s, size=16, fill=INK, weight=400, anchor="start", extra=""):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" {extra}>{s}</text>'


# ---- 1. prices: the example with three agents
def prices():
    b = ""
    cards = [(24, "Without prices the path cheats", RED, [("A", 0), ("B", 0), ("A", 0)], [90, 80], "90 + 80 = 170", "A is used twice, C never. Not a real order."),
             (512, "With prices it becomes a real order", AMBER, [("A", 25), ("B", 25), ("C", -50)], [90, 40], "90 + 40 &#8722; 25 &#8722; 25 + 50 = 130", "Every agent once. A, B, A is now worth only 95.")]
    for x, head, col, path, gains, total, note in cards:
        b += f'<rect x="{x}" y="24" width="464" height="272" rx="12" fill="{CARD}"/>' + text(x + 28, 64, head, 20, INK, 700)
        for i, (a, p) in enumerate(path):
            cx = x + 82 + i * 150
            if i < 2:
                b += (f'<path d="M{cx + 36} 146 H{cx + 106}" stroke="{SOFT}" stroke-width="2"/><path d="M{cx + 104} 140 l10 6 l-10 6 z" fill="{SOFT}"/>'
                      + text(cx + 73, 132, gains[i], 17, INK, 600, "middle"))
            twice = path[0][0] == path[2][0] and i != 1
            c = RED if twice else (col if col == AMBER else BLUE)
            b += f'<circle cx="{cx}" cy="146" r="30" fill="{BG}" stroke="{c}" stroke-width="3"/>' + text(cx, 154, a, 23, INK, 700, "middle")
            b += text(cx, 203, "price 0" if not p else (f"price {p}" if p > 0 else f"bonus {-p}"), 15, SOFT if p <= 0 and p != -50 else AMBER, 400, "middle")
        b += text(x + 28, 246, total, 20, INK, 700) + text(x + 28, 273, note, 15, SOFT)
    save("prices.svg", 1000, 320, "Three agents: without prices the best path uses agent A twice, with prices it uses every agent once", b)


# ---- 2. beam: a real small search, drawn place by place
def beam():
    n, width = 14, 9
    parents, rank, alive = hero.run(n, width, 34)
    X, Y = (lambda k: 70 + k * 860 / (n - 1)), (lambda r: 100 + r * 26)
    b = text(40, 50, "Beam search: at every place, keep only the best partial orders", 20, INK, 700)
    for k in range(n):
        g = ""
        for c, q in enumerate(parents[k]):
            on = alive[k][c]
            if k:
                m = (X(k - 1) + X(k)) / 2
                g += f'<path d="M{X(k-1):.1f} {Y(q)} C{m:.1f} {Y(q)} {m:.1f} {Y(c)} {X(k):.1f} {Y(c)}" fill="none" stroke="{BLUE}" stroke-width="1.3" opacity="{.75 if on else .28}"/>'
        for c in range(len(parents[k])):
            on = alive[k][c]
            g += f'<circle cx="{X(k):.1f}" cy="{Y(c)}" r="5" fill="{BLUE if on else BG}" stroke="{BLUE}" stroke-width="1.5" opacity="{1 if on else .55}"/>'
        b += f'<g class="s" style="animation-name:a{k}">{g}</g>'
    d = f"M{X(0):.1f} {Y(rank[0])}" + "".join(f" C{(X(k-1)+X(k))/2:.1f} {Y(rank[k-1])} {(X(k-1)+X(k))/2:.1f} {Y(rank[k])} {X(k):.1f} {Y(rank[k])}" for k in range(1, n))
    b += f'<path class="w" pathLength="1" d="{d}" fill="none" stroke="{AMBER}" stroke-width="4" stroke-linecap="round"/>'
    y = Y(width - 1) + 46
    b += text(X(0), y, "place 1", 15, SOFT, 400, "middle") + text(X(n - 1), y, f"place {n}", 15, SOFT, 400, "middle")
    b += (f'<circle cx="255" cy="{y-5}" r="5" fill="{BLUE}"/>' + text(268, y, "leads to a finished order", 15, SOFT) + f'<circle cx="468" cy="{y-5}" r="5" fill="{BG}" stroke="{BLUE}" stroke-width="1.5"/>'
          + text(481, y, "dies out later", 15, SOFT) + f'<path d="M610 {y-5} h26" stroke="{AMBER}" stroke-width="4"/>' + text(646, y, "the winner", 15, SOFT))
    save("beam.svg", 1000, y + 26, "Animated: a real small beam search. The order that wins was not always the leader on the way", b,
         "@media (prefers-reduced-motion:no-preference){.s{animation:a0 10s infinite both}.w{stroke-dasharray:1;animation:p 10s infinite both}}"
         + "".join(f"@keyframes a{k}{{0%,{k * 3.4:.1f}%{{opacity:0}}{k * 3.4 + 3:.1f}%,96%{{opacity:1}}100%{{opacity:0}}}}" for k in range(n)) +
         "@keyframes p{0%,55%{stroke-dashoffset:1;opacity:0}56%{opacity:1}72%,96%{stroke-dashoffset:0;opacity:1}100%{stroke-dashoffset:0;opacity:0}}")
    print("beam.svg: rank of the winner", [r + 1 for r in rank])


# ---- 3. best public score after every day
def score():
    data = [(8, 890.42), (9, 900.91), (15, 903.41), (16, 912.49), (17, 914.40), (19, 914.78), (20, 914.97), (22, 915.10)]
    x0, x1, y0, y1 = 76, 944, 372, 92
    X, Y = (lambda d: x0 + (d - 8) * (x1 - x0) / 14), (lambda v: y0 - (v - 888) * (y0 - y1) / 28)
    b = text(40, 50, "Best public score, December 2026", 20, INK, 700)
    for v in (890, 895, 900, 905, 910, 915):
        b += f'<path d="M{x0} {Y(v):.1f} H{x1}" stroke="{GRID}" stroke-width="1"/>' + text(x0 - 12, Y(v) + 5, v, 14, SOFT, 400, "end")
    for d in range(8, 23, 2): b += text(X(d), y0 + 28, f"Dec {d}", 14, SOFT, 400, "middle")
    step = f"M{X(8):.1f} {Y(890.42):.1f}" + "".join(f" H{X(d):.1f} V{Y(v):.1f}" for d, v in data[1:])
    b += f'<path d="{step}" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-linejoin="round"/>'
    b += f'<path d="M{X(16):.1f} {Y(903.41):.1f} V{Y(912.49):.1f}" stroke="{AMBER}" stroke-width="5" stroke-linecap="round"/>'
    for d, v in data: b += f'<circle cx="{X(d):.1f}" cy="{Y(v):.1f}" r="5" fill="{AMBER if d == 16 else BLUE}" stroke="{BG}" stroke-width="2"/>'
    b += text(X(9) + 14, Y(890.42) - 10, "890.4 &#160;first evening: simulated annealing", 15, INK, 400, "start", EDGE)
    b += text(X(9) + 6, Y(900.91) - 14, "900.9 &#160;better annealing", 15, INK, 400, "start", EDGE)
    b += text(X(15) - 12, Y(903.41) - 14, "903.4 &#160;five AI models, each alone", 15, INK, 400, "end", EDGE)
    b += text(X(16) + 18, Y(907.3), "+9.1 in one day", 18, AMBER, 700, "start", EDGE) + text(X(16) + 18, Y(907.3) + 22, "the new idea: prices + beam search (and repairs)", 15, INK, 400, "start", EDGE)
    b += text(X(22), Y(915.10) - 14, "915.1", 17, INK, 700, "end")
    save("score.svg", 1000, 424, "Best public score by day: 890.4 on December 8, 903.4 on December 15, 912.5 on December 16 after the new idea, 915.1 on December 22", b)


# ---- 4. who brought the points (numbers and rules: benchmark/README.md)
def team():
    data = [("Claude Opus", 9.12, 7.62, 10.62), ("Gemini Neon", 2.28, 1.12, 3.43), ("Claude Fable", 1.55, 1.03, 2.07),
            ("Gemini Carbon", 0.87, 0.00, 1.73), ("GPT Astra", 0.52, 0.52, 0.53), ("Claude Sonnet", 0.15, 0.15, 0.15)]
    x0, x1, top, row = 190, 900, 104, 46
    X = lambda v: x0 + v * (x1 - x0) / 11
    b = text(40, 50, "Points each model brought, December 15 to 22", 20, INK, 700) + text(40, 76, "From 900.5 to 915.0. Thin line: the range for other ways to split shared work", 15, SOFT)
    bottom = top + row * len(data)
    for v in (0, 2, 4, 6, 8, 10):
        b += f'<path d="M{X(v):.1f} {top} V{bottom}" stroke="{GRID}" stroke-width="1"/>' + text(X(v), bottom + 24, v, 14, SOFT, 400, "middle")
    for i, (name, v, lo, hi) in enumerate(data):
        y = top + row * i + row / 2
        w = X(v) - x0
        r = min(4, w / 2)
        b += text(x0 - 14, y + 5, name, 16, INK, 400, "end")
        b += f'<path d="M{x0} {y-11} H{x0+w-r:.1f} q{r:.1f} 0 {r:.1f} {r:.1f} V{y+11-r:.1f} q0 {r:.1f} {-r:.1f} {r:.1f} H{x0} z" fill="{BLUE}"/>'
        if hi - lo > .1:
            b += f'<path d="M{X(lo):.1f} {y} H{X(hi):.1f} M{X(lo):.1f} {y-6} v12 M{X(hi):.1f} {y-6} v12" stroke="{BG}" stroke-width="5"/>'
            b += f'<path d="M{X(lo):.1f} {y} H{X(hi):.1f} M{X(lo):.1f} {y-6} v12 M{X(hi):.1f} {y-6} v12" stroke="{INK}" stroke-width="2"/>'
        b += text(X(max(v, hi)) + 14, y + 6, f"{v:.1f}", 17, INK, 700)
    save("ai-team.svg", 1000, bottom + 48, "Points each model brought from December 15 to 22: Opus 9.1, Neon 2.3, Fable 1.6, Carbon 0.9, Astra 0.5, Sonnet 0.1", b)


# ---- 5. scoreboard of the model benchmark
def benchmark():
    full = {"Opus": "Claude Opus", "Neon": "Gemini Neon", "Fable": "Claude Fable", "Carbon": "Gemini Carbon", "Astra": "GPT Astra", "Sonnet": "Claude Sonnet"}
    alone, points, kept = count.alone(), count.together(), count.promises()
    top, row, bottom = 128, 46, 128 + 46 * 6
    A, P = (lambda v: 180 + (v - 875) * 7.6), (lambda v: 480 + v * 17)
    b = text(40, 50, "Model benchmark: alone, together, and what a promise is worth", 20, INK, 700)
    for x, head, note in ((180, "Alone, from zero", "score on Codeforces"), (480, "For the team", "points of 14.5"), (726, "Promises tested again", "one square = one promise")):
        b += text(x, 88, head, 16, INK, 700) + text(x, 108, note, 14, SOFT)
    old = alone["old_solver"]
    b += f'<path d="M{A(old):.1f} {top} V{bottom}" stroke="{SOFT}" stroke-width="1.5" stroke-dasharray="4 4"/>' + text(A(old), bottom + 22, f"our old solver {old:.1f}", 14, SOFT, 400, "middle")
    b += f'<path d="M{P(0):.1f} {top} V{bottom}" stroke="{GRID}" stroke-width="1"/>'
    for i, m in enumerate(count.MODELS):
        y = top + row * i + row / 2
        b += f'<path d="M40 {y + row / 2} H960" stroke="{GRID}" stroke-width="1"/>' + text(40, y + 5, full[m], 16)
        if m in alone:
            left = 890 < alone[m] < old
            b += f'<circle cx="{A(alone[m]):.1f}" cy="{y}" r="6" fill="{BLUE}"/>' + text(A(alone[m]) + (-14 if left else 14), y + 5, f"{alone[m]:.1f}", 15, INK, 600, "end" if left else "start", EDGE)
        else:
            b += text(180, y + 5, "did not take part", 14, SOFT)
        v = points[m][0]
        w, r = v * 17, min(4, v * 8)
        b += f'<path d="M{P(0)} {y-9} H{P(0)+w-r:.1f} q{r:.1f} 0 {r:.1f} {r:.1f} V{y+9-r:.1f} q0 {r:.1f} {-r:.1f} {r:.1f} H{P(0)} z" fill="{BLUE}"/>' + text(P(v) + 10, y + 5, f"{v:.1f}", 15, INK, 600)
        held, small, wrong = kept[m]
        for k in range(held + small + wrong):
            x, z = 726 + k % 13 * 13, y - 11 + k // 13 * 13 if held + small + wrong > 13 else y - 5
            fill, line = (BLUE, BLUE) if k < held else (BG, BLUE) if k < held + small else (BG, RED)
            b += f'<rect x="{x + .75}" y="{z + .75}" width="8.5" height="8.5" rx="1.5" fill="{fill}" stroke="{line}" stroke-width="1.5"/>'
            if k >= held + small: b += f'<path d="M{x + 2.8} {z + 2.8} l4.4 4.4 m0 -4.4 l-4.4 4.4" stroke="{RED}" stroke-width="1.4"/>'
        b += text(960, y + 5, f"{held} of {held + small + wrong}", 15, INK, 600, "end")
    y = bottom + 22
    b += f'<rect x="726.75" y="{y - 9.25}" width="8.5" height="8.5" rx="1.5" fill="{BLUE}"/>' + text(741, y, "held", 14, SOFT)
    b += f'<rect x="782.75" y="{y - 9.25}" width="8.5" height="8.5" rx="1.5" fill="{BG}" stroke="{BLUE}" stroke-width="1.5"/>' + text(797, y, "smaller", 14, SOFT)
    b += f'<rect x="858.75" y="{y - 9.25}" width="8.5" height="8.5" rx="1.5" fill="{BG}" stroke="{RED}" stroke-width="1.5"/><path d="M860.8 {y - 7.2} l4.4 4.4 m0 -4.4 l-4.4 4.4" stroke="{RED}" stroke-width="1.4"/>' + text(873, y, "wrong", 14, SOFT)
    save("benchmark.svg", 1000, bottom + 46, "Model benchmark. Alone: " + ", ".join(f"{m} {alone[m]:.1f}" for m in count.MODELS if m in alone) + ". Points for the team: "
         + ", ".join(f"{m} {points[m][0]:.1f}" for m in count.MODELS) + ". Promises that held: " + ", ".join(f"{m} {kept[m][0]} of {sum(kept[m])}" for m in count.MODELS), b)


prices(); beam(); score(); team(); benchmark()
