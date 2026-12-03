"""States in the larger boxes against the 1x box (squares_map_table.csv), same phi and R_T.

    python validity_checks/boxes.py         # b5 b6 b7; with b9: boxes.py 5 6 7 9

Prints only. Uses squares_map.classify. Needs summary.csv in each batch folder. Slab starts (b8) are left out.
"""
import os,sys
os.environ["JAX_PLATFORMS"]="cpu";os.environ["OPTSIM_X64"]="0"
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from runs import RESULTS_DIR as R
import state_diagrams as SD
from squares_map import classify
if __name__=="__main__":
    rows=[]
    for b in [f"collective_b{x}" for x in (sys.argv[1:] or "567")]:
        s=pd.read_csv(R/b/"summary.csv");s["batch"]=b;rows.append(s)
    s=pd.concat(rows);s=s[s.run.str.contains(r"_A\d+$")].copy()     # random starts, 1500 s
    s["A"]=s.run.str.extract(r"_A(\d+)$")[0].astype(int);s["R_T"]=s.R_T_um.astype(float).round(2)
    with ProcessPoolExecutor(8) as ex: q=list(ex.map(SD.measure_run,[R/b/r for b,r in zip(s.batch,s.run)]))
    s["stopped"],s["head_on"]=zip(*q);s["state"]=[classify(r) for _,r in s.iterrows()]
    t=pd.read_csv(R/"state_diagrams/squares_map_table.csv")
    st=pd.read_csv(R/"state_diagrams/state_table.csv");st=st[(st.kind=="square")&(st.drive_kind=="circle")&st.design.isna()].copy();st["R_T"]=st.R_T_um.astype(float).round(2)
    inf=st[~np.isfinite(st.R_T)].copy();inf["state"]=[classify(r) for _,r in inf.iterrows()]
    t=pd.concat([t[["phi","R_T","rho_disp","stopped","head_on","cl_max","state"]],inf[["phi","R_T","rho_disp","stopped","head_on","cl_max","state"]]])
    m=s[["phi","R_T","A","N","rho_disp","stopped","head_on","cl_max","state"]].merge(t,on=["phi","R_T"],how="left",suffixes=("","_1x")).sort_values(["phi","R_T","A"])
    print(m[["phi","R_T","A","N","rho_disp_1x","rho_disp","stopped_1x","stopped","head_on_1x","head_on","cl_max_1x","cl_max","state_1x","state"]].round(2).to_string(index=False))
    k=m[m.state_1x.notna()]
    print("\ncompared",len(k),"same state",(k.state==k.state_1x).sum())
    for c in ("rho_disp","stopped","head_on","cl_max"): print(c,"ratio large/1x: median %.2f  range %.2f-%.2f"%((k[c]/k[c+"_1x"]).median(),(k[c]/k[c+"_1x"]).min(),(k[c]/k[c+"_1x"]).max()))
