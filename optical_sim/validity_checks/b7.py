"""Cluster growth and head-on pairs over time for the b7 runs (plus b4/b6 for comparison).

    python validity_checks/b7.py        # prints only. Also holds the helpers used by dimer.py

Length L = 2 pi sum(S) / sum(k S) over k < 2 pi / 6 l: typical spacing of the clusters.
Pair survival here counts touching pairs that also touch later; see dimer.py for real separations.
"""
import os,sys
os.environ["JAX_PLATFORMS"]="cpu";os.environ["OPTSIM_X64"]="0"
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, analysis as A, spheropolygon as S
from runs import load_run
R=Path(__file__).resolve().parents[1]/"results"
core,r=S.core_of("square");l=S.SIDE
def find(b,lab): return next((R/b).glob(f"*_{lab}"),None)
def load(d):
    q=load_run(d);m=q["meta"];return np.asarray(q["centers"]),np.asarray(q["angles"]),float(q["box"]),m
def coarsen(a):
    b,lab=a;d=find(b,lab)
    if d is None:return lab,None
    X,TH,box,m=load(d);T=len(X);N=X.shape[1];rows=[]
    edges=[0,94,188,375,562,750,938,1125,1312,1500]
    for a0,b0 in zip(edges[:-1],edges[1:]):
        L=[];c=[];cm=[];df=[]
        for f in np.linspace(a0,b0-1,5).astype(int):
            x=np.mod(X[f],box)
            k,s=A.structure_factor_radial(x,box,2*np.pi/(6*l))
            # first-moment length with background S=... weighted by S(k), k<2pi/6l
            L.append(2*np.pi*s.sum()/(k*s).sum()/l)
            sz=np.bincount(A.clusters(N,A.contacts(X[f],TH[f],box,core,r,.02e-6)))
            c.append(sz.max());cm.append((sz**2).sum()/N)
        rows.append(((a0+b0)//2,np.mean(L),np.std(L),np.mean(c),np.mean(cm)))
    z=np.load(d/"structure.npz");h=z["phi_hist"];ce=.5*(z["phi_bins"][1:]+z["phi_bins"][:-1])
    area=h/ce;area/=area.sum();g=[area[(ce>=i*.1)&(ce<(i+1)*.1)].sum() for i in range(12)]
    return lab,(rows,g,N)
def arrest(a):
    b,lab=a;d=find(b,lab)
    if d is None:return lab,None
    X,TH,box,m=load(d);T=len(X);N=X.shape[1]
    v0=float(m["F_N"])/float(m["resistance_body"][0][0])
    dd=np.diff(X,axis=0);dd-=box*np.round(dd/box);sp=np.linalg.norm(dd,axis=-1)/v0
    n=len(sp)//20;st=(sp[:n*20].reshape(n,20,N).mean(1)<.25)
    w=max(1,int(round(250/20)))
    frac=[(int((i*w+w/2)*20),st[i*w:(i+1)*w].mean()) for i in range(n//w)]
    def pairs(f): return set(map(tuple,np.sort(A.contacts(X[f],TH[f],box,core,r,.02e-6),axis=1)))
    surv=[]
    ts=[t for t in (750,1499,3000,4500) if t<T-1]
    for t0 in ts:
        p0=pairs(t0);surv.append((t0,len(p0),[(t1,round(len(p0&pairs(t1))/max(len(p0),1),3)) for t1 in (1499,3000,4500,T-1) if t1>t0 and t1<T]))
    # stopped particles at end: cluster sizes
    f=T-1;lab_=A.clusters(N,A.contacts(X[f],TH[f],box,core,r,.02e-6));sz=np.bincount(lab_)
    s=sz[lab_][st[-1]];dist=np.bincount(np.minimum(s,6),minlength=7)/max(len(s),1)
    un=sp  # isolated speed
    return lab,(frac,surv,dist,N,float(st[-50:].mean()) ,bool(m.get("neighbor_buffer_overflow")),bool(np.isnan(X).any()))
if __name__=="__main__":
    C=[("collective_b7","square_phi0.40_RTinf_A16"),("collective_b7","square_phi0.40_RT40_A16"),("collective_b7","square_phi0.50_RT15_A16"),
       ("collective_b7","square_phi0.40_RTinf_A4"),("collective_b7","square_phi0.45_RT15_A4"),("collective_b7","square_phi0.45_RT20_A4"),("collective_b7","square_phi0.45_RT40_A4"),
       ("collective_b6","square_phi0.40_RT20_A16"),("collective_b6","square_phi0.40_RT40_A4"),("collective_b6","square_phi0.50_RT40_A16")]
    L=[("collective_b7",f"square_phi{p}_RT{x}_T6000") for p,x in (("0.10","7.5"),("0.10","12.5"),("0.175","7.5"),("0.175","12.5"))]
    L+=[("collective_b4","square_phi0.10_RT7.5"),("collective_b4","square_phi0.175_RT7.5")]
    with ProcessPoolExecutor(6) as ex:
        for lab,o in ex.map(coarsen,C):
            print("##",lab)
            if o is None: print("missing");continue
            for q in o[0]: print("  t=%5d  L=%.1f±%.1f l  clmax=%.0f  clmean=%.0f"%q)
            print("  area-weighted phi_loc hist per 0.1:",np.round(o[1],3))
        for lab,o in ex.map(arrest,L):
            print("##",lab)
            if o is None: print("missing");continue
            print("  stopped(t):",[(t,round(float(v),2)) for t,v in o[0]])
            print("  contact survival:",o[1]);print("  cluster size of stopped (1..5,6+):",np.round(o[2],2)[1:],"N",o[3],"last-50-window stopped",round(o[4],2),"overflow",o[5],"nan",o[6])
