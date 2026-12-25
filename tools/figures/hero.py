"""Makes docs/images/hero.png. Every thin line is a partial order that a real beam search kept (demo/toy.py,
64 agents, 400 kept per place, last round). Height = its rank at that place. Amber = the order that won in the end.

    python tools/figures/hero.py PATH_TO_CHROME_OR_EDGE"""
import json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "demo"))
import toy


def run(n, width, seed, rounds=5):
    """One real search: parents of every kept partial order, the winner's rank at every place, and who has a finished child."""
    trace = []
    toy.solve(toy.Problem(n, seed), width=width, rounds=rounds, trace=trace, log=lambda *_: None)
    layers, order = trace[-1]
    parents, agents = [l[0] for l in layers], [l[1] for l in layers]
    K = len(layers)
    for cand in np.flatnonzero(agents[-1] == order[-1]):
        c, rank = int(cand), []
        for k in range(K - 1, -1, -1):
            if agents[k][c] != order[k]: break
            rank.append(c)
            c = int(parents[k][c])
        if len(rank) == K: break
    alive = [np.zeros(len(a), bool) for a in agents]
    alive[-1][:] = True
    for k in range(K - 1, 0, -1): alive[k - 1][np.unique(parents[k][alive[k]])] = True
    return [p.tolist() for p in parents], rank[::-1], [a.astype(int).tolist() for a in alive]


PAGE = """<!doctype html><meta charset=utf8><style>
body{margin:0;background:#0b1020;width:1280px;height:640px;overflow:hidden;position:relative;font-family:'Segoe UI',Inter,system-ui,sans-serif}
canvas{position:absolute;left:0;top:0;width:1280px;height:640px}
.t{position:absolute;left:72px;top:62px}
.a{color:#ffb020;font-weight:700;font-size:20px;letter-spacing:.2em}
.b{color:#fff;font-weight:700;font-size:62px;line-height:1.12;letter-spacing:-.02em;margin:12px 0 14px}
.c{color:#aebbd6;font-size:25px}
.n{position:absolute;right:28px;bottom:16px;color:#8d9bb8;font-size:15px}.n b{color:#ffb020}
</style><canvas id=c width=2560 height=1280></canvas>
<div class=t><div class=a>MULTI-AGENT ROUTING</div><div class=b>500 agents. 5 seconds. One order.</div>
<div class=c>Lagrangian prices + beam search, in C++20 and AVX2</div></div>
<div class=n>From a real run of a small version. Blue: partial orders the search kept. <b>Amber: the one that won</b></div>
<script>const [P,rank,alive]=DATA,W=WIDTH,K=P.length,g=document.getElementById('c').getContext('2d');g.scale(2,2);
const X=k=>k*1280/(K-1),Y=r=>290+r*300/(W-1);
const curve=(k,q,c)=>{const a=X(k-1),b=X(k),m=(a+b)/2;g.moveTo(a,Y(q));g.bezierCurveTo(m,Y(q),m,Y(c),b,Y(c))};
function lines(on,col,w,every){g.strokeStyle=col;g.lineWidth=w;for(let k=1;k<K;k++)P[k].forEach((q,c)=>{if(alive[k][c]==on&&c%every==0){g.beginPath();curve(k,q,c);g.stroke()}})}
lines(0,'rgba(74,120,235,.10)',.7,2);lines(1,'rgba(125,175,255,.26)',.8,1);
g.fillStyle='rgba(150,190,255,.30)';for(let k=1;k<K;k++)P[k].forEach((q,c)=>{if(c%6==0)g.fillRect(X(k)-.6,Y(c)-.6,1.2,1.2)});
const f=g.createLinearGradient(0,470,0,600);f.addColorStop(0,'rgba(11,16,32,0)');f.addColorStop(1,'rgba(11,16,32,.75)');g.fillStyle=f;g.fillRect(0,470,1280,170);
for(const [w,a] of [[14,.10],[7,.22],[3,1]]){g.strokeStyle=`rgba(255,176,32,${a})`;g.lineWidth=w;g.beginPath();rank.forEach((r,k)=>{if(k)curve(k,rank[k-1],r)});g.stroke()}
</script>"""

if __name__ == "__main__":
    width = 400
    SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    data = run(64, width, SEED)
    rank = data[1]
    print("rank of the winner: median", int(np.median(rank)), "worst", max(rank), "first at", rank.count(0), "of", len(rank))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = os.path.join(tmp, "hero.html")
        open(page, "w", encoding="utf8").write(PAGE.replace("DATA", json.dumps(data)).replace("WIDTH", str(width)))
        subprocess.run([sys.argv[1], "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", f"--user-data-dir={tmp}/p", "--window-size=1280,640",
                        f"--screenshot={os.path.join(ROOT, 'docs', 'images', 'hero.png')}", "file:///" + page.replace("\\", "/")], check=True, capture_output=True, timeout=60)
