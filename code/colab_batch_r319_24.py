import os; os.chdir("/content")
import json, platform
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e:
    print("torch unavailable", e)
print("python", platform.python_version(), "numpy", np.__version__, "pandas", pd.__version__)

df = pd.read_csv("vnf_synthetic_dataset.csv")
print("csv rows", len(df), "cols", list(df.columns))
groups = list(df.groupby(["vnf_type","scenario","replication"], sort=True))
print("series", len(groups), "lengths", sorted(set(len(g) for _,g in groups)))

def acf(x, max_lag=120):
    x = np.asarray(x, float); x = x - x.mean(); d = float((x*x).sum())
    return np.array([float((x[:len(x)-h]*x[h:]).sum()/d) for h in range(max_lag+1)])
def pacf(r, max_lag=120):
    p = np.zeros(max_lag+1); p[0]=1; phi=np.zeros(max_lag+1); phi[1]=r[1]; p[1]=r[1]
    for k in range(2, max_lag+1):
        num = r[k]-sum(phi[j]*r[k-j] for j in range(1,k))
        den = 1.0-sum(phi[j]*r[j] for j in range(1,k))
        a = num/den; new=phi.copy()
        for j in range(1,k): new[j]=phi[j]-a*phi[k-j]
        new[k]=a; phi=new; p[k]=a
    return p

lags=[1,5,10,20,30,40,60,80,120]
res={}
for name, sl in [("training_only_2016", slice(0,2016)), ("full_2880", slice(0,2880))]:
    A=[]; P=[]
    for _,g in groups:
        r=acf(g["cpu_usage"].to_numpy()[sl]); A.append(r); P.append(pacf(r))
    A=np.array(A); P=np.array(P); n=2016 if "training" in name else 2880
    res[name]={"n_per_series":n,"bound":round(float(1.96/np.sqrt(n)),4),
      "acf_mean":{str(h):round(float(A[:,h].mean()),3) for h in lags},
      "acf_range":{str(h):[round(float(A[:,h].min()),3),round(float(A[:,h].max()),3)] for h in lags},
      "pacf_mean":{str(h):round(float(P[:,h].mean()),3) for h in lags}}
    print(name, json.dumps(res[name]))
json.dump(res, open("acf_pacf_training_only_results.json","w"), indent=2)

# Figure 8 regeneration, LoadBalancer SuddenSpike rep3, CPU threshold label
z=np.load("test_predictions.npz"); yh=z["y_pred_hybrid"]
keys=[k for k,_ in groups]; s=keys.index(("LoadBalancer","SuddenSpike",3))
vals=groups[s][1]["cpu_usage"].to_numpy(); demand=vals[2448:]
pred30=yh[s*312:(s+1)*312,29]; pred60=yh[s*312:(s+1)*312,59]
def run(system):
    n=1; pending=[]; last=-10**9; low=0; per=[]; acts=[]
    for t in range(60,372):
        still=[]
        for et,d in pending:
            if et<=t: n=max(1,n+d)
            else: still.append((et,d))
        pending=still; cpu=demand[t]/n; per.append(cpu)
        if t-last>=10:
            hi = cpu>75 if system=="reactive" else (pred30[t-60]/n>75 or pred60[t-60]/n>75)
            lo = cpu<30 if system=="reactive" else pred30[t-60]/n<30
            if hi: pending.append((t+10,1)); acts.append(t); last=t; low=0
            elif lo:
                low+=1
                if low>=3 and n+sum(d for _,d in pending)>1:
                    n=max(1,n-1); acts.append(t); last=t; low=0
            else: low=0
    return np.array(per), acts
reac,ar=run("reactive"); pred,ap=run("predictive")
minutes=(np.arange(60,372)-60)*0.5; dem=demand[60:372]
print("fig8 reactive actions",ar,"predictive",ap,"breach steps",int((reac>85).sum()),int((pred>85).sum()))
fig,ax=plt.subplots(figsize=(6.8,3.4))
ax.plot(minutes,dem,color="#7f7f7f",lw=1.0,alpha=.7,label="Actual Load (demand)")
ax.plot(minutes,reac,color="#1f77b4",lw=1.2,label="Reactive System (per-instance CPU)")
ax.plot(minutes,pred,color="#d62728",lw=1.2,label="Predictive System (per-instance CPU)")
ax.axhline(75,color="#7f7f7f",ls=":",lw=1.0); ax.axhline(85,color="#d62728",ls=":",lw=1.0)
ax.text(156,87.5,"CPU threshold 85%",fontsize=8,color="#d62728",ha="right",va="bottom")
ax.text(156,71,"Scale-out threshold 75%",fontsize=8,color="#555555",ha="right",va="top")
ax.set_xlabel("Time (minutes from simulation start)"); ax.set_ylabel("CPU Usage (%)")
ax.set_xlim(0,minutes[-1]); ax.set_ylim(0,100); ax.grid(True,alpha=.3)
ax.legend(loc="upper left",fontsize=9,framealpha=.95); fig.tight_layout()
fig.savefig("figure8_per_instance_cpu.png",dpi=200); print("saved figure8")

sens=json.load(open("autoscale_sensitivity_results.json"))
print("SENS keys", list(sens.keys()))
grid=sens.get("grid") or sens.get("configurations") or sens
print(json.dumps(grid,indent=1)[:6000])
ps=json.load(open("per_series_errors.json")); print("PER_SERIES",json.dumps(ps,indent=1)[:4000])
