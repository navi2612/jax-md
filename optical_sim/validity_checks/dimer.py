"""Lifetimes of touching pairs in the 6000 s runs of b7 (R_T 7.5 and 12.5 um, phi 0.10 and 0.175).

    python validity_checks/dimer.py     # prints only

A pair counts as separated once its centres were more than 2 l apart (touching squares: at most 1.41 l).
"""
import os,sys
os.environ["JAX_PLATFORMS"]="cpu";os.environ["OPTSIM_X64"]="0"
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,os.path.dirname(__file__))
import numpy as np, analysis as A
from b7 import load,R,core,r,l,find
for p,x in (("0.10","7.5"),("0.10","12.5"),("0.175","7.5"),("0.175","12.5")):
    X,TH,box,m=load(find("collective_b7",f"square_phi{p}_RT{x}_T6000"));T=len(X)
    print("##",p,x)
    for t0 in (750,1499,3000):
        q=A.contacts(X[t0],TH[t0],box,core,r,.02e-6)
        d=X[:,q[:,1]]-X[:,q[:,0]];d-=box*np.round(d/box);D=np.linalg.norm(d,axis=-1)/l
        # true break-up: centres further than 2 l apart at any time after t0 (max touching distance ~1.41 l)
        far=np.maximum.accumulate(D[t0:]>2.0,axis=0)
        print("  t0",t0,"pairs",len(q),"never separated >2 l by +750/+1500/+3000/end:",[round(float(1-far[min(k,len(far)-1)].mean()),2) for k in (750,1500,3000,T)])
