"""Two-peak test: is there a dilute and a dense phase?

    python validity_checks/dens.py          # b1 b4 b5 b6 b7 -> results/validity_check/density_peaks_b14567.csv
    python validity_checks/dens.py 8        # only b8 (slab starts); several batches: dens.py 6 7 8 9

Local area fraction: particles in a disk of radius 3, 4 or 5 l at 4000 random points x particle area / disk
area, 25 frames of the last third of the run. Histogram on whole particle counts (fixed bins gave a false
peak), smoothed by 0.04 in area fraction. The 6000 s runs are left out.
lo, hi: peak positions. dip: lowest value between the peaks / lower peak (1 = one peak).
dip_halves: the same for the two halves of the frames.
"""
import os,sys
os.environ["JAX_PLATFORMS"]="cpu";os.environ["OPTSIM_X64"]="0"
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, spheropolygon as S
from scipy.ndimage import gaussian_filter1d
from runs import load_run
R=Path(__file__).resolve().parents[1]/"results";l=S.SIDE
def one(a):
    d,rad=a[:2]                                          # a[2:] = optional time window (first, last frame)
    q=load_run(d);m=q["meta"];X=np.asarray(q["centers"]);box=float(q["box"]);T,N=X.shape[:2]
    f0,f1=a[2:] if len(a)>2 else (int(T*2/3),T-1)
    from scipy.spatial import cKDTree
    # local area fraction in a disk of radius rad*l at random points (area weighted), last third, 25 frames
    rng=np.random.default_rng(0);v=[]
    for f in np.linspace(f0,f1,25).astype(int):
        x=np.mod(X[f],box);x[x>=box]=0
        p=rng.random((4000,2))*box
        c=cKDTree(x,boxsize=box).query_ball_point(p,rad*l,return_length=True)
        v.append(c)
    v=np.concatenate(v);u=S.AREA/(np.pi*(rad*l)**2)      # density step of one particle
    h=np.bincount(v,minlength=int(1.2/u)+1).astype(float);h/=h.sum();c=np.arange(len(h))*u
    g=gaussian_filter1d(h,0.04/u,mode="nearest")         # same smoothing width 0.04 for every radius
    # block error of the smoothed histogram is judged by splitting frames in two halves
    hv=[gaussian_filter1d(np.bincount(x,minlength=len(h)).astype(float)/len(x),0.04/u,mode="nearest") for x in np.array_split(v,2)]
    def peaks(g):
        pk=[i for i in range(len(g)) if (i==0 or g[i]>g[i-1]) and (i==len(g)-1 or g[i]>=g[i+1]) and g[i]>0.08*g.max()]
        if len(pk)<2: return None
        best=None
        for i in pk:
            for j in pk:
                if j>i:
                    dip=g[i:j+1].min()/min(g[i],g[j])
                    if best is None or dip<best[0]: best=(dip,c[i],c[j])
        return best
    res=dict(phi=m["phi"],RT=round(float(m["R_T_m"])*1e6,1),A=m.get("area_factor",1),rad=rad,N=N,seed=m.get("seed",0),start=m.get("start","random"))
    z=peaks(g);zz=[peaks(x) for x in hv]
    res.update(lo=z[1] if z else c[int(np.argmax(g))],hi=z[2] if z else np.nan,dip=z[0] if z else 1.0,
               dip_halves="/".join(f"{(q[0] if q else 1):.2f}" for q in zz))
    return res
if __name__=="__main__":
    batches=sys.argv[1:] or list("14567");jobs=[]
    for b in batches:
        for d in (R/f"collective_b{b}").glob("*square_phi*"):
            if "T6000" in d.name or "lin" in d.name or "rot" in d.name or not (d/"metadata.json").exists(): continue
            for rad in (3,4,5): jobs.append((d,rad))
    with ProcessPoolExecutor(10) as ex: t=pd.DataFrame(list(ex.map(one,jobs,chunksize=2)))
    t.to_csv(R/"validity_check"/f"density_peaks_b{''.join(batches)}.csv",index=False)
    pd.set_option("display.width",200)
    print("=== large boxes (A>=4)");print(t[t.A>=4].sort_values(["rad","phi","RT","A"]).drop(columns=["seed"]).round(2).to_string(index=False))
    u=t[(t.A==1)&(t.seed==0)&(t.rad==3)]
    if u.empty: sys.exit()
    print("=== 1x, seed 0: dip (1 = single peak), rad 3 l")
    print(u.pivot_table(index="phi",columns="RT",values="dip").iloc[::-1].round(2).to_string())
    print("=== 1x peak positions lo/hi, rad 3")
    u=u.assign(p=u.lo.round(2).astype(str)+"/"+u.hi.round(2).astype(str));print(u.pivot(index="phi",columns="RT",values="p").iloc[::-1].to_string())
