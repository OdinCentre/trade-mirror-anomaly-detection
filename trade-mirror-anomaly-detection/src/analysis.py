import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, precision_recall_fscore_support, average_precision_score

DATA, OUT = sys.argv[1], sys.argv[2]
SEED = 42
d = pd.read_csv(DATA)

# ---------- features ----------
d["y"] = np.log(d["import_value_fob"])                    # target: what the importer reports
d["log_export_value"] = np.log(d["export_value"])
for c in ["export_kg", "import_kg"]:
    d[f"{c}_missing"] = d[c].isna() | (d[c] <= 0)
    d[f"log_{c}"] = np.log(d[c].where(d[c] > 0)).fillna(0)
d["hub_involved"] = d["hub_involved"].astype(int)
for c in ["exporter_name", "importer_name", "product"]:
    d[c] = d[c].astype(str)

NUM = ["log_export_value", "log_export_kg", "log_import_kg", "export_kg_missing", "import_kg_missing", "hub_involved", "year"]
CAT = ["product", "exporter_name", "importer_name"]
for c in ["export_kg_missing", "import_kg_missing"]: d[c] = d[c].astype(int)

train = d[d["year"] <= 2022].copy()   # temporal split: learn from 2019-2022
test  = d[d["year"] == 2023].copy()   # test on unseen year 2023

pre = ColumnTransformer([("num", StandardScaler(), NUM),
                         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
models = {
    "Linear regression (Ridge)": Pipeline([("pre", pre), ("m", Ridge(alpha=1.0))]),
    "Random forest": Pipeline([("pre", pre), ("m", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
    "Gradient boosting": Pipeline([("pre", pre), ("m", HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=SEED))]),
}

# ---------- RQ1/RQ2 part A: prediction quality ----------
rows, preds = [], {}
for name, m in models.items():
    m.fit(train[NUM + CAT], train["y"])
    p = m.predict(test[NUM + CAT]); preds[name] = p
    rows.append({"Model": name,
                 "MAE (log)": mean_absolute_error(test["y"], p),
                 "RMSE (log)": mean_squared_error(test["y"], p) ** 0.5,
                 "R²": r2_score(test["y"], p),
                 "Median error (%)": (np.exp(np.median(np.abs(test["y"] - p))) - 1) * 100})
# naive baseline: importer = exporter (classic mirror assumption)
p0 = test["log_export_value"].values; preds["Mirror-gap rule (baseline)"] = p0
rows.append({"Model": "Mirror-gap rule (baseline)", "MAE (log)": mean_absolute_error(test["y"], p0),
             "RMSE (log)": mean_squared_error(test["y"], p0) ** 0.5, "R²": r2_score(test["y"], p0),
             "Median error (%)": (np.exp(np.median(np.abs(test["y"] - p0))) - 1) * 100})
perf = pd.DataFrame(rows).round(3)
perf.to_csv(f"{OUT}/table1_prediction_performance.csv", index=False)
print("TABLE 1 - prediction on 2023 test set (n=%d, train n=%d)\n" % (len(test), len(train)), perf.to_string(index=False), "\n")

# ---------- part B: injection experiment ----------
# Plant synthetic misinvoicing in 10% of 2023 flows: importer value inflated or deflated by a factor.
# Score = |actual - predicted| (log). Larger = more suspicious. Repeat over 30 random seeds.
FACTORS = [1.25, 1.5, 2.0, 3.0]
RATE, REPS = 0.10, 30
res = []
for f in FACTORS:
    for r in range(REPS):
        rng = np.random.default_rng(1000 * r + int(f * 100))
        n = len(test); k = int(RATE * n)
        idx = rng.choice(n, k, replace=False)
        sign = rng.choice([-1, 1], k)                 # over- and under-invoicing
        label = np.zeros(n, int); label[idx] = 1
        y_obs = test["y"].values.copy(); y_obs[idx] += sign * np.log(f)
        for name, p in preds.items():
            score = np.abs(y_obs - p)
            thr = np.quantile(score, 1 - RATE)       # flag top 10% (same budget as an analyst)
            flag = (score >= thr).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(label, flag, average="binary", zero_division=0)
            res.append({"Manipulation": f"x{f}", "factor": f, "Model": name, "rep": r,
                        "AUC": roc_auc_score(label, score), "PR-AUC": average_precision_score(label, score),
                        "Precision": pr, "Recall": rc, "F1": f1})
res = pd.DataFrame(res)
summ = res.groupby(["Manipulation", "Model"])[["AUC", "PR-AUC", "Precision", "Recall", "F1"]].agg(["mean", "std"]).round(3)
summ.to_csv(f"{OUT}/table2_detection_results.csv")
mean_tab = res.groupby(["factor", "Model"])[["AUC", "Precision", "Recall", "F1"]].mean().round(3)
print("TABLE 2 - detection of planted misinvoicing (mean of %d runs, 10%% planted, top-10%% flagged)\n" % REPS, mean_tab.to_string(), "\n")

# ---------- part C: by product ----------
bp = []
for prod in ["Gold", "Electronics"]:
    sub = res.copy()
    mask = (test["product"] == prod).values
    for f in [1.5, 2.0]:
        for r in range(REPS):
            rng = np.random.default_rng(7000 + r + int(f * 10))
            n = len(test); k = int(RATE * n); idx = rng.choice(n, k, replace=False)
            sign = rng.choice([-1, 1], k); label = np.zeros(n, int); label[idx] = 1
            y_obs = test["y"].values.copy(); y_obs[idx] += sign * np.log(f)
            for name, p in preds.items():
                s = np.abs(y_obs - p)
                if label[mask].sum() > 0:
                    bp.append({"Product": prod, "factor": f, "Model": name, "AUC": roc_auc_score(label[mask], s[mask])})
bp = pd.DataFrame(bp).groupby(["Product", "factor", "Model"])["AUC"].mean().round(3).unstack("Model")
bp.to_csv(f"{OUT}/table3_auc_by_product.csv")
print("TABLE 3 - AUC by product\n", bp.to_string(), "\n")

# ---------- feature importance (gradient boosting, permutation) ----------
from sklearn.inspection import permutation_importance
gb = models["Gradient boosting"]
pi = permutation_importance(gb, test[NUM + CAT], test["y"], n_repeats=10, random_state=SEED, scoring="r2")
imp = pd.Series(pi.importances_mean, index=NUM + CAT).sort_values(ascending=False).round(3)
imp.to_csv(f"{OUT}/table4_feature_importance.csv", header=["R² drop when shuffled"])
print("TABLE 4 - feature importance (gradient boosting)\n", imp.to_string(), "\n")

# ---------- top real-data anomalies (no injection) ----------
test["pred_gb"] = preds["Gradient boosting"]; test["residual"] = test["y"] - test["pred_gb"]
top = test.reindex(test["residual"].abs().sort_values(ascending=False).index)
top = top[["product", "exporter_name", "importer_name", "export_value", "import_value", "log_gap", "residual", "hub_involved"]].head(15)
top["import_vs_model_x"] = np.exp(top["residual"]).round(2)
top.round(3).to_csv(f"{OUT}/table5_top_anomalies_2023.csv", index=False)
print("TABLE 5 - top 2023 anomalies flagged by gradient boosting\n", top.round(2).to_string(index=False))

# ---------- charts ----------
COL = {"Linear regression (Ridge)": "#257de0", "Random forest": "#f47230",
       "Gradient boosting": "#00b894", "Mirror-gap rule (baseline)": "#f2a600"}
MARK = {"Linear regression (Ridge)": "o", "Random forest": "s", "Gradient boosting": "D", "Mirror-gap rule (baseline)": "^"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})

def style(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.set_axisbelow(True)

# Fig 1: AUC vs manipulation size
fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
g = res.groupby(["factor", "Model"])["AUC"].mean().unstack()
for name in COL:
    ax.plot(range(len(FACTORS)), g[name].values, color=COL[name], lw=2, marker=MARK[name], ms=8, mec="white", mew=1.5, label=name)
ax.axhline(0.5, color="#999999", lw=1, ls="--"); ax.text(0.98, 0.485, "random guessing", ha="right", color="#666666", fontsize=8.5, transform=ax.get_yaxis_transform())
ax.set_xticks(range(len(FACTORS))); ax.set_xticklabels(["±25%", "±50%", "2× / ½", "3× / ⅓"])
ax.set_xlabel("Size of planted misinvoicing"); ax.set_ylabel("Detection AUC (1.0 = perfect)")
ax.set_ylim(0.45, 1.0); style(ax)
pass  # title removed for thesis
ax.legend(frameon=False, fontsize=9, loc="upper left"); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_detection_auc.png"); plt.close()

# Fig 2: predicted vs actual (GB)
fig, ax = plt.subplots(figsize=(6, 5.4), dpi=200)
for prod, c, mk in [("Electronics", "#257de0", "o"), ("Gold", "#f47230", "s")]:
    m = test["product"] == prod
    ax.scatter(test.loc[m, "pred_gb"], test.loc[m, "y"], s=14, color=c, marker=mk, alpha=0.6, edgecolor="white", lw=0.4, label=prod)
lo, hi = test["y"].min() - 1, test["y"].max() + 1
ax.plot([lo, hi], [lo, hi], color="#999999", lw=1, ls="--"); ax.text(0.98, 0.04, "dashed line = perfect prediction", color="#666666", fontsize=8.5, ha="right", transform=ax.transAxes)
ax.set_xlabel("Predicted importer value (log US$)"); ax.set_ylabel("Actual importer value (log US$)"); style(ax)
pass  # title removed for thesis
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_pred_vs_actual.png"); plt.close()

# Fig 3: feature importance
fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
labels = {"log_export_value": "Exporter-reported value", "log_import_kg": "Importer-reported weight", "log_export_kg": "Exporter-reported weight",
          "importer_name": "Importing country", "exporter_name": "Exporting country", "product": "Product", "year": "Year",
          "hub_involved": "Transit hub involved", "export_kg_missing": "Exporter weight missing", "import_kg_missing": "Importer weight missing"}
s = imp.clip(lower=0).sort_values()
ax.barh([labels[i] for i in s.index], s.values, color="#257de0", height=0.6)
for i, v in enumerate(s.values): ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8.5, color="#191919")
ax.set_xlabel("Drop in R² when the feature is shuffled"); ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
pass  # title removed for thesis
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_feature_importance.png"); plt.close()

# Fig 4: distribution of mirror gaps by product
fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
bins = np.linspace(-6, 6, 61)
for prod, c in [("Electronics", "#257de0"), ("Gold", "#f47230")]:
    ax.hist(d.loc[d["product"] == prod, "log_gap"].clip(-6, 6), bins=bins, color=c, alpha=0.65, label=prod, edgecolor="white", lw=0.5)
ax.axvline(0, color="#666666", lw=1); ax.set_xlabel("Mirror gap: log(importer value / exporter value), 0 = perfect match"); ax.set_ylabel("Number of trade flows")
style(ax); ax.legend(frameon=False)
pass  # title removed for thesis
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_mirror_gap_distribution.png"); plt.close()
print("\nCharts saved.")
