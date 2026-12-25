"""Builds the solver, makes a few test files, runs them one after the other and checks every answer.

    python tools/bench.py                      # 6 files, about 40 seconds
    python tools/bench.py --n 500 --seeds 3    # bigger
    python tools/bench.py --solver submission/2291A.cpp

These test files come from tools/generate.py. They are not the contest's files, so the points are not comparable
with the public table."""
import argparse, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = argparse.ArgumentParser()
a.add_argument("--solver", default="src/solver.cpp")
a.add_argument("--n", type=int, default=200)
a.add_argument("--seeds", type=int, default=1)
a.add_argument("--families", default="rand,gain,cost,risk,cons,mixed")
a.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
a = a.parse_args()

with tempfile.TemporaryDirectory() as tmp:
    exe = {}
    for name, src in (("solver", a.solver), ("score", "tools/score.cpp")):
        exe[name] = os.path.join(tmp, name + (".exe" if os.name == "nt" else ""))
        subprocess.run([a.cxx, "-O2", "-std=c++20", "-w", "-o", exe[name], os.path.join(ROOT, src)], check=True)
    total = bad = files = 0
    print(f"{'file':<14}{'points':>9}{'seconds':>9}  check")
    for family in a.families.split(","):
        for seed in range(1, a.seeds + 1):
            inp, out = os.path.join(tmp, "in.txt"), os.path.join(tmp, "out.txt")
            with open(inp, "w") as f:
                subprocess.run([sys.executable, os.path.join(ROOT, "tools/generate.py"), family, str(a.n), str(seed)], stdout=f, check=True)
            start = time.perf_counter()
            with open(inp) as fi, open(out, "w") as fo:
                code = subprocess.run([exe["solver"]], stdin=fi, stdout=fo).returncode
            seconds = time.perf_counter() - start
            line = subprocess.run([exe["score"], inp, out], capture_output=True, text=True).stdout
            ok = code == 0 and "INVALID" not in line
            points = float(line.split()[0])
            total, bad, files = total + points, bad + (not ok), files + 1
            print(f"{family + '_' + str(seed):<14}{points:>9.3f}{seconds:>9.2f}  {'valid' if ok else line.strip()}", flush=True)
    print(f"{'sum':<14}{total:>9.3f}           {files - bad} of {files} valid")
sys.exit(bad > 0)
