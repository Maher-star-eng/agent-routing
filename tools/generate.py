"""Makes test files. Every instance is guaranteed feasible (built around a hidden valid order).

Usage: python tools/generate.py FAMILY N SEED > instance.txt
Families:
  rand   uniform S/R, loose windows, few edges, loose budget
  gain   hidden high-S path (ATSP structure), loose budget
  cost   wide O/pin spread, budget tight around a near-Smith order
  risk   large structured R, small S
  cons   many precedence edges + narrow windows
  mixed  everything at once (moderate)
  forced every window is [i,i] (only one valid order)
  zero   all O=0, all S=0, R=0 (degenerate)
  maxval max L0, max prices, max O (big numbers; checks overflow)
"""
import random, sys, math

def fmt(x, lo, hi):
    x = min(max(x, lo), hi)
    k = random.random()
    if k < 0.2 and abs(x - round(x)) < 1e-9 or k < 0.05:
        return str(int(round(x)))
    if k < 0.4:
        return f"{x:.1f}"
    return f"{x:.3f}"

def cost_of(order, L0, O, pin, pout):
    T = L0; c = 0
    for a in order:
        c += pin[a] * T + pout[a] * O[a]; T += O[a]
    return c

def main():
    fam, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    import zlib
    random.seed(zlib.crc32(f"{fam}|{N}|{seed}".encode()))  # deterministic across runs
    rnd = random.random
    L0 = random.randint(1, 200000)
    Q = [rnd() * 100 for _ in range(N)]
    O = [random.randint(0, 50000) for _ in range(N)]
    pin = [random.randint(1, 10000) for _ in range(N)]
    pout = [random.randint(1, 10000) for _ in range(N)]
    if fam == "cost":
        # wide spread of ratios
        O = [int(50000 * rnd() ** 3) for _ in range(N)]
        pin = [max(1, int(10000 * rnd() ** 2)) for _ in range(N)]
    if fam == "zero":
        O = [0] * N
    if fam == "maxval":
        L0 = 200000; O = [50000] * N; pin = [10000] * N; pout = [10000] * N
    if fam == "zero" and seed % 2 == 0:
        Q = [0.0] * N

    # hidden order
    hidden = list(range(N)); random.shuffle(hidden)
    if fam in ("cost", "mixed"):
        noise = 0.3 if fam == "cost" else 1.0
        hidden.sort(key=lambda a: (O[a] / pin[a]) * math.exp(noise * random.gauss(0, 1)))
    hpos = [0] * N
    for k, a in enumerate(hidden): hpos[a] = k

    # S and R
    S = [[0.0] * N for _ in range(N)]
    R = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i == j or fam == "zero": continue
            if fam == "gain":
                S[i][j] = rnd() * 30
                R[i][j] = rnd() * 0.2
            elif fam == "risk":
                S[i][j] = rnd() * 20
                R[i][j] = rnd() ** 0.5
            elif fam == "mixed":
                S[i][j] = rnd() * 60
                R[i][j] = rnd()
            else:
                S[i][j] = rnd() * 100
                R[i][j] = rnd()
    if fam in ("gain", "mixed"):
        # good path: a random order (not the hidden one, so constraints/cost fight it)
        path = list(range(N)); random.shuffle(path)
        for k in range(N - 1):
            S[path[k]][path[k + 1]] = 70 + rnd() * 30
    if fam == "risk":
        path = list(range(N)); random.shuffle(path)
        for k in range(N - 1):
            R[path[k]][path[k + 1]] = rnd() * 0.05

    # precedence edges consistent with hidden
    if fam == "cons": M = min(5000, N * 10)
    elif fam == "mixed": M = min(5000, N * 3)
    elif fam in ("zero", "maxval", "forced"): M = min(5000, N)
    else: M = min(5000, N // 2)
    edges = set()
    tries = 0
    while len(edges) < M and tries < M * 20 and N >= 2:
        tries += 1
        a, b = random.sample(range(N), 2)
        if fam == "cons" and abs(hpos[a] - hpos[b]) > 20 and rnd() < 0.8: continue
        if hpos[a] > hpos[b]: a, b = b, a
        edges.add((a, b))
    edges = list(edges); random.shuffle(edges)

    # windows
    win = []
    for i in range(N):
        p = hpos[i] + 1
        if fam == "forced": l = r = p
        elif fam == "cons": l, r = max(1, p - random.randint(0, 15)), min(N, p + random.randint(0, 15))
        elif fam == "mixed": l, r = max(1, p - random.randint(0, N // 4 + 1)), min(N, p + random.randint(0, N // 4 + 1))
        else:
            if rnd() < 0.8: l, r = 1, N
            else: l, r = max(1, p - random.randint(0, N)), min(N, p + random.randint(0, N))
        win.append((l, r))

    c = cost_of(hidden, L0, O, pin, pout)
    factor = {"cost": 1.0 + rnd() * 0.05, "mixed": 1.1 + rnd() * 0.3}.get(fam, 1.5 + rnd() * 3)
    B = max(1, min(10 ** 15, int(math.ceil(c * factor))))
    assert c <= B

    out = [f"{N} {L0} {B}"]
    for i in range(N):
        out.append(f"{fmt(Q[i], 0, 100)} {O[i]} {pin[i]} {pout[i]}")
    for i in range(N):
        out.append(" ".join("0" if i == j else fmt(S[i][j], 0, 100) for j in range(N)))
    for i in range(N):
        out.append(" ".join("0" if i == j else fmt(R[i][j], 0, 1) for j in range(N)))
    out.append(str(len(edges)))
    for a, b in edges: out.append(f"{a + 1} {b + 1}")
    for l, r in win: out.append(f"{l} {r}")
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
