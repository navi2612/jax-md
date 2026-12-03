"""Slab start (b8) against random start (b6, b7), same phi and R_T, 4x box.

    python validity_checks/hysteresis.py      # prints, and writes results/validity_check/hysteresis_b8.csv

Per 250 s window (10 frames), one row per run:
  clmax   largest cluster / N          clmean  sum(size^2) / N, in particles
  rho     variance / mean of the counts in cells of about 3 l (rho_disp)
  L       typical cluster spacing [l], as in b7.py
  mode_x, mode_y   |sum exp(2 pi i x / box)| / N along x (slab normal) and y. A slab is large in x and small
                   in y; a uniform state gives about 1/sqrt(N) = 0.02.
Then the two-peak test of dens.py in the same window for both (1000-1499 s) and for the slab at 2500-2999 s.
"""
import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from b7 import load,R,core,r,l,A
import dens
COND=[("0.50","15"),("0.50","20"),("0.50","40"),("0.40","20"),("0.40","40"),("0.40","inf")]
def runs(p,rt):
    s=next((R/"collective_b8").glob(f"*_square_phi{p}_RT{rt}_A4_T3000_slab"))
    q=[d for b in ("6","7") for d in (R/f"collective_b{b}").glob(f"*_square_phi{p}_RT{rt}_A4")]
    assert len(q)==1,(p,rt,q)
    return [("random",q[0]),("slab",s)]
def series(a):
    st,d=a;X,TH,box,m=load(d);T,N=TH.shape;out=[]
    frames=[(0,[0])]+[(t,np.linspace(t,t+249,10).astype(int)) for t in range(0,T-249,250)]
    for i,(t,fs) in enumerate(frames):
        v=[]
        for f in fs:
            x=np.mod(X[f],box);x[x>=box]=0
            z=np.bincount(A.clusters(N,A.contacts(X[f],TH[f],box,core,r,.02e-6)))
            k,s=A.structure_factor_radial(x,box,2*np.pi/(6*l))
            e=np.abs(np.exp(2j*np.pi*x/box).mean(0))
            v.append((z.max()/N,(z**2).sum()/N,A.density_dispersion(x,box,3*l),2*np.pi*s.sum()/(k*s).sum()/l,e[0],e[1]))
        out.append((m["phi"],round(m["R_T_m"]*1e6,1),st,"t=0" if i==0 else f"{t}-{t+249}",*np.mean(v,0)))
    return out
if __name__=="__main__":
    J=[j for c in COND for j in runs(*c)]
    with ProcessPoolExecutor(8) as ex:
        t=pd.DataFrame([x for o in ex.map(series,J) for x in o],columns="phi RT start window clmax clmean rho L mode_x mode_y".split())
        D=[(d,rad,*w) for st,d in J for rad in (3,5) for w in ([(1000,1499)]+([(2500,2999)] if st=="slab" else []))]
        e=pd.DataFrame(list(ex.map(dens.one,D)));e.insert(0,"window",[f"{j[2]}-{j[3]}" for j in D])
    t.to_csv(R/"validity_check"/"hysteresis_b8.csv",index=False);e.to_csv(R/"validity_check"/"hysteresis_b8_density.csv",index=False)
    pd.set_option("display.width",200)
    for k,g in t.groupby(["phi","RT"],sort=False): print("\n##",k);print(g.drop(columns=["phi","RT"]).round(3).to_string(index=False))
    print(e.sort_values(["rad","phi","RT","start","window"]).drop(columns=["seed","A"]).round(2).to_string(index=False))
