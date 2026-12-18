import sys, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
DATA, OUT = sys.argv[1], sys.argv[2]
base = pd.read_csv(DATA)
NUM = ["log_export_value","log_export_kg","log_import_kg","export_kg_missing","import_kg_missing","hub_involved","year"]
CAT = ["product","exporter_name","importer_name"]
def prep(cif):
    d = base.copy()
    d["y"] = np.log(d["import_value"]/cif); d["log_export_value"] = np.log(d["export_value"])
    for c in ["export_kg","import_kg"]:
        d[f"{c}_missing"] = ((d[c].isna())|(d[c]<=0)).astype(int); d[f"log_{c}"] = np.log(d[c].where(d[c]>0)).fillna(0)
    d["hub_involved"] = d["hub_involved"].astype(int)
    for c in CAT: d[c] = d[c].astype(str)
    return d
def models():
    pre = lambda: ColumnTransformer([("num",StandardScaler(),NUM),("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT)])
    return {"Linear regression (Ridge)":Pipeline([("p",pre()),("m",Ridge(alpha=1.0))]),
            "Random forest":Pipeline([("p",pre()),("m",RandomForestRegressor(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=42))]),
            "Gradient boosting":Pipeline([("p",pre()),("m",HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,random_state=42))])}
def run(label, cif=1.06, rate=0.10, split="temporal", factor=2.0, reps=20):
    d = prep(cif)
    if split=="temporal": tr, te = d[d.year<=2022], d[d.year==2023]
    else: tr, te = train_test_split(d, test_size=0.2, random_state=42)
    preds = {}
    for n,m in models().items(): m.fit(tr[NUM+CAT], tr.y); preds[n]=m.predict(te[NUM+CAT])
    preds["Mirror-gap rule (baseline)"] = te.log_export_value.values + 0*np.log(cif) + (np.log(1.06/cif))*0
    rows=[]
    for n,p in preds.items():
        aucs=[]
        for r in range(reps):
            rng=np.random.default_rng(500+r); k=int(rate*len(te)); idx=rng.choice(len(te),k,replace=False)
            lab=np.zeros(len(te),int); lab[idx]=1; y=te.y.values.copy(); y[idx]+=rng.choice([-1,1],k)*np.log(factor)
            aucs.append(roc_auc_score(lab,np.abs(y-p)))
        rows.append({"Scenario":label,"Model":n,"R²":round(r2_score(te.y,p),3),"AUC (2× manipulation)":round(np.mean(aucs),3)})
    return rows
res=[]
res+=run("Main setup (CIF/FOB 6%, 10% planted, temporal split)")
res+=run("CIF/FOB factor 4%",cif=1.04)
res+=run("CIF/FOB factor 8%",cif=1.08)
res+=run("5% of flows planted",rate=0.05)
res+=run("20% of flows planted",rate=0.20)

t=pd.DataFrame(res); t.to_csv(f"{OUT}/table6_robustness.csv",index=False)
print(t.pivot(index="Scenario",columns="Model",values="AUC (2× manipulation)").to_string())
print(t.pivot(index="Scenario",columns="Model",values="R²").to_string())
