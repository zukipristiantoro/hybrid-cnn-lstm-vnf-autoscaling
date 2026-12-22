import os; os.chdir("/content")
import json, platform
import numpy as np, pandas as pd
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e:
    print("torch unavailable", e)
print("python", platform.python_version(), "numpy", np.__version__, "pandas", pd.__version__)
df = pd.read_csv("vnf_synthetic_dataset.csv")
groups = list(df.groupby(["vnf_type","scenario","replication"], sort=True))
print("rows", len(df), "series", len(groups))
train_means = np.array([g["cpu_usage"].to_numpy()[:2016].mean() for _,g in groups])
pooled_train_mean = float(np.concatenate([g["cpu_usage"].to_numpy()[:2016] for _,g in groups]).mean())
def metrics(y, p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return {"n":int(len(y)),"MAE":round(float(np.abs(y-p).mean()),2),
            "RMSE":round(float(np.sqrt(((y-p)**2).mean())),2),
            "R2":round(float(1-((y-p)**2).sum()/((y-y.mean())**2).sum()),3),
            "bias":round(float((p-y).mean()),2)}
res={"pooled_training_mean_cpu":round(pooled_train_mean,2),"baselines":{}}
for step in (30,60):
    Y=[]; pers=[]; tmean_pool=[]; tmean_series=[]; testmean=[]
    for si,(_,g) in enumerate(groups):
        cpu=g["cpu_usage"].to_numpy(); seg=cpu[2448:]
        for t in range(60,372):
            Y.append(seg[t+step]); pers.append(seg[t-1])
            tmean_pool.append(pooled_train_mean); tmean_series.append(train_means[si])
    Y=np.array(Y)
    res["baselines"][f"step{step}"]={
        "persistence_last_observed":metrics(Y,pers),
        "pooled_training_mean":metrics(Y,tmean_pool),
        "per_series_training_mean":metrics(Y,tmean_series),
        "test_mean_reference":metrics(Y,np.full_like(Y,Y.mean()))}
    print("step",step,json.dumps(res["baselines"][f"step{step}"]))
# Event exploration for R3-30 (transparent definitions, demand basis)
z=np.load("test_predictions.npz"); yh=z["y_pred_hybrid"]
ev={}
for step,idx in ((30,29),(60,59)):
    tp=fp=fn=tn=0
    for si,(_,g) in enumerate(groups):
        seg=g["cpu_usage"].to_numpy()[2448:]
        pred=yh[si*312:(si+1)*312,idx]
        for j,t in enumerate(range(60,372)):
            actual = seg[t+step] > 85.0
            warned = pred[j] > 75.0
            tp+= actual and warned; fp+= (not actual) and warned
            fn+= actual and not warned; tn+= (not actual) and not warned
    ev[f"step{step}"]={"definition":"actual demand CPU at t+step >85% vs hybrid forecast for t+step >75% (scale-out threshold), per window",
        "TP":int(tp),"FP":int(fp),"FN":int(fn),"TN":int(tn),
        "precision":round(tp/(tp+fp),3) if tp+fp else None,
        "recall":round(tp/(tp+fn),3) if tp+fn else None}
    print("event",step,json.dumps(ev[f"step{step}"]))
res["event_exploration"]=ev
json.dump(res, open("baseline_event_results.json","w"), indent=2)
print("saved baseline_event_results.json")
