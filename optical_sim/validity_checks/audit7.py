"""Numerics check of all runs of one batch, and growth exponents for the 16x runs of b6/b7.

    python validity_checks/audit7.py        # b7, plus the growth exponents
    python validity_checks/audit7.py 8      # any other batch: numerics check only

Prints, per run: frames, N, number of samples of free particles (no contact), their mean speed / v0 and
turning rate / set rate (nan for straight squares), median and maximum overlap in contacts [nm],
neighbor list overflow, NaN in the positions, force provenance class.
"""
import os,sys
os.environ["JAX_PLATFORMS"]="cpu";os.environ["OPTSIM_X64"]="0"
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));sys.path.insert(0,os.path.dirname(__file__))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, analysis as A, spheropolygon as S
from b7 import load,R,core,r,l
def audit(d):
    X,TH,box,m=load(d);T,N=TH.shape;v0=float(m["F_N"])/float(m["resistance_body"][0][0]);rt=m["R_T_m"]
    w=0 if np.isinf(rt) else v0/rt; arc=1 if w==0 else 2*np.sin(w/2)/w
    sp=[];om=[];ov=[]
    for f in np.linspace(20,T-2,60).astype(int):
        p0=A.contacts(X[f],TH[f],box,core,r,.5e-6);p1=A.contacts(X[f+1],TH[f+1],box,core,r,.5e-6)
        fr=np.ones(N,bool)
        for p in(p0,p1):
            if len(p):fr[p.ravel()]=False
        dd=X[f+1]-X[f];dd-=box*np.round(dd/box);sp.append(np.linalg.norm(dd,axis=1)[fr]/(v0*arc))
        om.append(((TH[f+1]-TH[f]+np.pi)%(2*np.pi)-np.pi)[fr])
        p=A.contacts(X[f],TH[f],box,core,r,0.)
        if len(p):
            i,j=p.T;e=X[f][j]-X[f][i];e-=box*np.round(e/box)
            ov.append(2*r-A.core_gap(core,X[f][i],X[f][i]+e,TH[f][i],TH[f][j]))
    sp=np.concatenate(sp);om=np.concatenate(om);ov=np.concatenate(ov)*1e9
    return d.name,T,N,len(sp),sp.mean(),om.mean()/w if w else np.nan,np.median(ov),ov.max(),m.get("neighbor_buffer_overflow"),bool(np.isnan(X).any()),m["force_provenance"]["class"]
if __name__=="__main__":
    n=sys.argv[1] if len(sys.argv)>1 else "7"
    ds=sorted(p for p in (R/f"collective_b{n}").glob(f"b{n}_*") if (p/"trajectory.npz").exists())
    if not ds: sys.exit(f"no finished runs in results/collective_b{n}")
    with ProcessPoolExecutor(6) as ex:
        print("run T N nfree speed omega med_ov_nm max_ov_nm overflow nan class")
        for o in ex.map(audit,ds): print(*[round(float(v),3) if isinstance(v,(float,np.floating)) else v for v in o])
    if n!="7": sys.exit()
    # growth of the typical cluster spacing L (b7.py): exponents of fixed b6 and b7 runs
    for b,lab in (("collective_b7","square_phi0.40_RTinf_A16"),("collective_b7","square_phi0.40_RT40_A16"),("collective_b6","square_phi0.40_RT20_A16"),("collective_b7","square_phi0.50_RT15_A16"),("collective_b6","square_phi0.50_RT40_A16")):
        d=next((R/b).glob(f"*_{lab}"));X,TH,box,m=load(d);t=np.arange(50,1500,25);L=[]
        for f in t:
            k,s=A.structure_factor_radial(np.mod(X[f],box),box,2*np.pi/(6*l));L.append(2*np.pi*s.sum()/(k*s).sum()/l)
        L=np.array(L);fit=lambda a,b_:np.polyfit(np.log(t[(t>=a)&(t<b_)]),np.log(L[(t>=a)&(t<b_)]),1)[0]
        print(lab,"exponent 50-500 s %.3f, 500-1000 s %.3f, 750-1500 s %.3f"%(fit(50,500),fit(500,1000),fit(750,1500)),"L(last 300 s)=%.1f"%L[t>=1200].mean())
