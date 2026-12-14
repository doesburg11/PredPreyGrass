"""Hamilton's rule for rescue gifts between predators, from stored results (README.md). No new simulation.

    .conda/bin/python research_notes/kin_selection_hamilton/calculate.py
"""
import gzip
import json

import numpy as np

R=[json.loads(l) for l in gzip.open("predpreygrass/evolutionary/continuous_space/rescue_gift_simulation/data/check/results.jsonl.gz","rt")]
rng=np.random.default_rng(0); name={("today",0):"births as today, give 4 below 5 keep 10",("rare",0):"give 4 below 5 keep 17",("rare",1):"give 4 below 5 keep 19",("rare",2):"give 2 below 3 keep 19"}
for h,H in ((0,4000),(1,8000)):
  for k,nm in name.items():
    m=np.array([[r["r"]["events"],*r["r"]["diff"][h]] for r in R if (r["kind"],r["i"])==k],float)
    def st(m,r):
        s=m.sum(axis=-2); b,c,o=s[...,1]/s[...,0],-s[...,2]/s[...,0],s[...,3]/s[...,0]; return b,c,o,r*b-c
    bt=m[rng.integers(0,len(m),(5000,len(m)))]
    b,c,o,_=st(m,0); bb,bc,bo,_=st(bt,0)
    brk=np.percentile(bc/bb,[2.5,97.5])
    line=f"{H} {nm}: b {b:.3f} c {c:.3f} others {o:.3f} b/c {b/c:.2f} break-even r {c/b:.2f} [{brk[0]:.2f},{brk[1]:.2f}]"
    for r in (.25,.5,.58,1):
        e=st(m,r)[3]; q=np.percentile(st(bt,r)[3],[2.5,97.5]); line+=f" | r{r}: {e:+.3f} [{q[0]:+.3f},{q[1]:+.3f}] ratio {r*b/c:.2f}"
    # others' loss falls partly on kin: excess relatedness .058 of those nearby
    line+=f" | r.5 minus .058*loss {(.5*b-c+.058*o):+.3f}"
    print(line)
