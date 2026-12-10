"""Rebuild paper experiments and compare the key numeric outputs to shipped references."""
import csv, math, os, subprocess, sys
from pathlib import Path

def run(*args):
    print("Running",*args,flush=True)
    subprocess.run([sys.executable,*args],check=True)

def verify(file,ref):
    def load(p):
        with p.open(encoding="utf8",newline="") as f:
            return list(csv.reader(f))
    def same(x,y):
        try:
            return math.isclose(float(x),float(y),abs_tol=1e-6)
        except ValueError:
            return x==y
    a,b=load(file),load(ref)
    if len(a)!=len(b) or any(len(x)!=len(y) or not all(same(i,j) for i,j in zip(x,y)) for x,y in zip(a,b)):
        raise ValueError(f"Results differ: {file}")
    print("Verified",file)

if __name__=="__main__":
    os.chdir(Path(__file__).resolve().parent)
    run("-m","unittest","discover","-s","tests")
    for name in ("race","race-qwen","race-guarded","continual","continual-qwen","evolve"):
        out=Path("runs",name)
        flags=["--cache","examples/race_qwen.json"] if "-" in name else []
        if name=="race-guarded":
            flags.append("--guard")
        run("-m","tabletop."+name.split("-")[0],"--out",str(out),*flags)
        verify(out/"metrics.csv",Path("reference",name,"metrics.csv"))
    verify(out/"few_shot.csv",Path("reference/evolve/few_shot.csv"))
    run("paper/analysis.py")
    print("All reference tables matched. See runs/ and paper/.")
