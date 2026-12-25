import json, httpx, numpy as np, pandas as pd
from datetime import date, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from anuman.store import Store
from anuman.sources import ELEXON, _parallel
f=Store(Path("data")).load()
d=f["demand"]["demand"]; d=d[~d.index.duplicated()]
o=f["operator"].reset_index(); o["demand"]=d.reindex(o["time"]).to_numpy(); o=o.dropna(subset=["demand"])
o["m"]=pd.to_datetime(o["issued"]).dt.strftime("%Y-%m"); o["e"]=o["operator"]-o["demand"]
print(o.groupby("m").agg(days=("issued","nunique"),bias=("e","mean"),mae=("e",lambda x:x.abs().mean()),sd=("e","std")).round(0).to_string())
print("issued days total",f["operator"]["issued"].nunique(),"demand nan",f["demand"]["demand"].isna().sum(),"weather nan",f["weather"].isna().sum().to_dict())
r=o[o["m"]>="2026-10"]; h=r["time"].dt.hour
print("bias by hour",r.groupby(h)["e"].mean().round(0).to_dict())
# the other definition of demand
days=[date(2026,12,1)+timedelta(days=i*7) for i in range(4)]
rows=[x for rep in _parallel([(f"{ELEXON}/demand/outturn",{"settlementDateFrom":str(a),"settlementDateTo":str(a+timedelta(days=6)),"format":"json"}) for a in days]) for x in rep["data"]]
t=pd.DataFrame(rows); t.index=pd.to_datetime(t["startTime"],utc=True); t=t[~t.index.duplicated()]
q=o[o["time"]>="2026-12-01"].set_index("time")
for c in("initialDemandOutturn","initialTransmissionSystemDemandOutturn"):
    e=q["operator"]-t[c].reindex(q.index).astype(float); print(c,"bias",round(e.mean()),"mae",round(e.abs().mean()),"sd",round(e.std()))
# what does the feed hold on different dates and publish times
def ask(p):
    j=_parallel([(f"{ELEXON}/forecast/demand/day-ahead/history",{"publishTime":p,"format":"json"})])[0]["data"]
    return p,len(j),sorted({x["boundary"] for x in j}),{x["publishTime"] for x in j},[x["nationalDemand"] for x in j[:2]],j[0]["startTime"] if j else None
for p in("2024-03-05T09:00Z","2024-03-05T10:00Z","2025-03-05T09:00Z","2025-09-05T09:00Z","2026-02-05T09:00Z","2026-07-05T09:00Z","2026-07-05T12:00Z","2026-12-10T09:00Z","2026-12-10T12:30Z","2026-12-10T17:00Z"): print(*ask(p))
rep=_parallel([(f"{ELEXON}/datasets/NDF",{"publishDateTimeFrom":"2026-12-10T08:00Z","publishDateTimeTo":"2026-12-10T13:00Z","format":"json"}),(f"{ELEXON}/datasets/NDF",{"publishDateTimeFrom":"2025-03-05T08:00Z","publishDateTimeTo":"2025-03-05T13:00Z","format":"json"})])
for j in rep:
    n=pd.DataFrame(j["data"]); print(n.shape, n.columns.tolist()); 
    if len(n): print(n.head(2).to_dict("records")); print(n.groupby(["publishTime","boundary"]).size().to_string())
