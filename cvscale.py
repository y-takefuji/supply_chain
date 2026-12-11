import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm
import statsmodels.api as sm
from scipy import stats
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             accuracy_score, roc_curve, confusion_matrix)

# ---------------------------------------------------------
# 1. Load data, drop first (ID) column
# ---------------------------------------------------------
df = pd.read_csv("global_supply_chain_risk_2026.csv")
df = df.drop(columns=df.columns[0])          # first column = ID

TARGET = "Disruption_Occurred"
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
df[TARGET] = df[TARGET].astype(int)

# ---------------------------------------------------------
# 2. Encode strings using dtype (object/category -> numeric codes)
#    Category codes use no label information (no leakage).
#    Median imputation is deferred to the training rows (see build_features).
# ---------------------------------------------------------
str_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
str_cols = [c for c in str_cols if c != TARGET]

raw = df[str_cols].copy()                     # keep original labels for graph building

for c in str_cols:
    df[c] = df[c].astype("category").cat.codes     # NaN -> -1

num_cols = df.select_dtypes(include=[np.number]).columns.drop(TARGET)

print("Shape:", df.shape)
print("Target balance:\n", df[TARGET].value_counts(normalize=True).round(3))
print("Encoded string columns:", str_cols)

# ---------------------------------------------------------
# 3. Choose graph columns (uses only column cardinality, not the target)
#    Edit SRC_COL / DST_COL manually if you know the right ones.
# ---------------------------------------------------------
SRC_COL, DST_COL = None, None
if len(str_cols) >= 2:
    cand = sorted(str_cols, key=lambda c: raw[c].nunique(), reverse=True)
    cand = [c for c in cand if 2 <= raw[c].nunique() <= 200]
    if len(cand) >= 2:
        SRC_COL, DST_COL = cand[0], cand[1]

print("Graph edges built from:", SRC_COL, "->", DST_COL)

weight_col = num_cols[0] if len(num_cols) else None

# ---------------------------------------------------------
# 3b. Graph construction (from the rows passed in ONLY).
#     No target-derived edge attributes are used.
# ---------------------------------------------------------
def build_graph(idx):
    G = nx.DiGraph()
    if not (SRC_COL and DST_COL):
        return G
    tmp = pd.DataFrame({
        "src": raw.loc[idx, SRC_COL].astype(str).values,
        "dst": raw.loc[idx, DST_COL].astype(str).values,
        "w":   df.loc[idx, weight_col].abs().values if weight_col else 1.0,
    })
    agg = tmp.groupby(["src", "dst"]).agg(w=("w", "sum"),
                                          n=("w", "size")).reset_index()
    for _, r in agg.iterrows():
        G.add_edge(r.src, r.dst, capacity=float(r.w) + 1e-6, count=int(r.n))
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return G

# ---------------------------------------------------------
# 4. Nonparametric graph features per node
# ---------------------------------------------------------
def graph_features(G):
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    UG = nx.Graph(G.to_undirected())
    k = min(200, G.number_of_nodes())
    feats = pd.DataFrame(index=list(G.nodes))
    feats["betweenness"] = pd.Series(nx.betweenness_centrality(G, k=k, seed=0))
    feats["closeness"]   = pd.Series(nx.closeness_centrality(G))
    feats["pagerank"]    = pd.Series(nx.pagerank(G, weight="capacity"))
    feats["in_deg"]      = pd.Series(dict(G.in_degree()))
    feats["out_deg"]     = pd.Series(dict(G.out_degree()))
    feats["kcore"]       = pd.Series(nx.core_number(UG))
    feats["clustering"]  = pd.Series(nx.clustering(UG))
    artic = set(nx.articulation_points(UG))
    feats["is_articulation"] = [int(n in artic) for n in feats.index]
    return feats.fillna(0)

# ---------------------------------------------------------
# 5. Min-cut membership (capacity bottleneck)
# ---------------------------------------------------------
def add_min_cut(G, gf):
    min_cut_node = {n: 0 for n in G.nodes}
    if G.number_of_nodes() > 2:
        H = G.copy()
        sources = [n for n in H if H.in_degree(n) == 0]
        sinks   = [n for n in H if H.out_degree(n) == 0]
        if sources and sinks:
            for s in sources:
                H.add_edge("SRC", s, capacity=1e12)
            for t in sinks:
                H.add_edge(t, "SNK", capacity=1e12)
            try:
                _, (reach, non_reach) = nx.minimum_cut(H, "SRC", "SNK")
                for u in reach:
                    for v in H[u]:
                        if v in non_reach:
                            if u in min_cut_node: min_cut_node[u] += 1
                            if v in min_cut_node: min_cut_node[v] += 1
            except Exception as e:
                print("Min-cut skipped:", e)
    if len(gf):
        gf["min_cut_edges"] = pd.Series(min_cut_node)
    return gf

# ---------------------------------------------------------
# 6. Leakage-free feature builder (hybrid features)
#    Graph, node features and median imputation are fitted on TRAIN rows
#    only, then applied to the evaluation rows. Unseen nodes -> 0.
# ---------------------------------------------------------
def build_features(tr_idx, te_idx):
    tr_idx = np.asarray(tr_idx); te_idx = np.asarray(te_idx)

    # median imputation fitted on train rows only
    med = df.loc[tr_idx, num_cols].median()
    base = df.drop(columns=[TARGET]).copy()
    base[num_cols] = base[num_cols].fillna(med)

    # graph from train rows only
    G = build_graph(tr_idx)
    gf = graph_features(G)
    gf = add_min_cut(G, gf)

    if SRC_COL and DST_COL and len(gf):
        def attach(idx):
            s = gf.add_prefix("src_").reindex(raw.loc[idx, SRC_COL].astype(str).values)
            d = gf.add_prefix("dst_").reindex(raw.loc[idx, DST_COL].astype(str).values)
            s.index = idx; d.index = idx
            return pd.concat([base.loc[idx], s, d], axis=1).fillna(0)
        Xtr, Xte = attach(tr_idx), attach(te_idx)
    else:
        Xtr, Xte = base.loc[tr_idx], base.loc[te_idx]

    keep = Xtr.columns[Xtr.nunique() > 1]          # drop constants (train only)
    return Xtr[keep], Xte[keep], G, gf

# ---------------------------------------------------------
# 7. Model factory functions (fit on train, return probabilities)
# ---------------------------------------------------------
def fit_predict_rf(Xa, ya, Xb):
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                               class_weight="balanced", random_state=42, n_jobs=-1)
    m.fit(Xa, ya)
    return m.predict_proba(Xb)[:, 1], m

def prep_glm(Xa, Xb, cols):
    sc = StandardScaler().fit(Xa)
    Xa_s = pd.DataFrame(sc.transform(Xa), columns=cols, index=Xa.index)
    Xb_s = pd.DataFrame(sc.transform(Xb), columns=cols, index=Xb.index)
    corr = Xa_s.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if (upper[c] > 0.98).any()]
    Xa_g = sm.add_constant(Xa_s.drop(columns=drop), has_constant="add")
    Xb_g = sm.add_constant(Xb_s.drop(columns=drop), has_constant="add")
    return Xa_g, Xb_g, sc, drop

def fit_predict_glm_standard(Xa, ya, Xb):
    """Standard GLM: plain unweighted logistic regression
    (Binomial family, logit link). No class re-weighting."""
    Xa_g, Xb_g, sc, drop = prep_glm(Xa, Xb, Xa.columns)
    res = sm.GLM(ya, Xa_g,
                 family=sm.families.Binomial(link=sm.families.links.Logit())).fit()
    return res.predict(Xb_g).values, (res, sc, drop)

def fit_predict_glm_balanced(Xa, ya, Xb):
    """Class-balanced GLM: frequency weights (n_neg/n_pos for positives)."""
    Xa_g, Xb_g, sc, drop = prep_glm(Xa, Xb, Xa.columns)
    spw = (ya == 0).sum() / max((ya == 1).sum(), 1)
    w = np.where(ya == 1, spw, 1.0)
    res = sm.GLM(ya, Xa_g,
                 family=sm.families.Binomial(link=sm.families.links.Logit()),
                 freq_weights=w).fit()
    return res.predict(Xb_g).values, (res, sc, drop)

def fit_predict_xgb(Xa, ya, Xb):
    spw = (ya == 0).sum() / max((ya == 1).sum(), 1)
    params = dict(learning_rate=0.05, max_depth=5, min_child_weight=2,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                  scale_pos_weight=spw, objective="binary:logistic",
                  eval_metric="auc", tree_method="hist",
                  random_state=42, n_jobs=-1)
    # early stopping on a validation slice of the TRAIN fold only
    Xf, Xv, yf, yv = train_test_split(Xa, ya, test_size=0.2,
                                      stratify=ya, random_state=42)
    m = XGBClassifier(n_estimators=1000, early_stopping_rounds=50, **params)
    m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m

def fit_predict_cat(Xa, ya, Xb):
    spw = (ya == 0).sum() / max((ya == 1).sum(), 1)
    Xf, Xv, yf, yv = train_test_split(Xa, ya, test_size=0.2,
                                      stratify=ya, random_state=42)
    m = CatBoostClassifier(
        iterations=1000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        scale_pos_weight=spw, loss_function="Logloss", eval_metric="AUC",
        od_type="Iter", od_wait=50, random_seed=42, thread_count=-1,
        verbose=False, allow_writing_files=False,
    )
    m.fit(Xf, yf, eval_set=(Xv, yv), use_best_model=True)
    return m.predict_proba(Xb)[:, 1], m

MODELS = {
    "GLM-Standard": fit_predict_glm_standard,
    "GLM-Balanced": fit_predict_glm_balanced,
    "RandomForest": fit_predict_rf,
    "XGBoost":      fit_predict_xgb,
    "CatBoost":     fit_predict_cat,
}

# ---------------------------------------------------------
# 8. Metrics: class-wise F1, sensitivity, specificity, overall metrics
#    Threshold per fold = Youden's J chosen on a train-fold slice
#    (never on the evaluation fold). The graph for the threshold slice is
#    rebuilt from the inner-fit rows only. GLM-Standard uses 0.5.
# ---------------------------------------------------------
FIXED_THRESHOLD = {"GLM-Standard": 0.5}      # models not listed use Youden's J

def youden_threshold(y_true, proba):
    fpr, tpr, thr = roc_curve(y_true, proba)
    return thr[np.argmax(tpr - fpr)]

def sens_spec(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return sens, spec

def fold_metrics(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    f1_c = f1_score(y_true, pred, average=None, labels=[0, 1], zero_division=0)
    sens, spec = sens_spec(y_true, pred)
    return {
        "F1_class0":   f1_c[0],
        "F1_class1":   f1_c[1],
        "F1_macro":    f1_score(y_true, pred, average="macro", zero_division=0),
        "Sensitivity": sens,
        "Specificity": spec,
        "Precision_1": precision_score(y_true, pred, zero_division=0),
        "Accuracy":    accuracy_score(y_true, pred),
        "ROC_AUC":     roc_auc_score(y_true, proba),
    }

def mean_ci(values, conf=0.95):
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = v.mean()
    if n < 2:
        return m, m, m
    se = stats.sem(v)
    h = se * stats.t.ppf((1 + conf) / 2, n - 1)
    return m, m - h, m + h

def inner_split_thresholds(tr_idx, seed):
    """Threshold tuning: split TRAIN rows into fit/thr; rebuild graph from fit rows."""
    tr_idx = np.asarray(tr_idx)
    fit_idx, thr_idx = train_test_split(
        tr_idx, test_size=0.2, stratify=df.loc[tr_idx, TARGET], random_state=seed)
    Xf, Xt, _, _ = build_features(fit_idx, thr_idx)
    yf, yt = df.loc[fit_idx, TARGET], df.loc[thr_idx, TARGET]
    thr = {}
    for name, fn in MODELS.items():
        if name in FIXED_THRESHOLD:
            thr[name] = FIXED_THRESHOLD[name]
        else:
            p, _ = fn(Xf, yf, Xt)
            thr[name] = youden_threshold(yt, p)
    return thr

# ---------------------------------------------------------
# 9. Repeated stratified CV (5 folds x 3 repeats = 15 estimates)
#    Graph/features rebuilt inside every fold from training rows only.
# ---------------------------------------------------------
N_SPLITS, N_REPEATS = 5, 3
rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
y = df[TARGET]

fold_records = {name: [] for name in MODELS}
for fold_id, (tr_idx, te_idx) in enumerate(rskf.split(df, y), 1):
    Xa, Xb, _, _ = build_features(tr_idx, te_idx)
    ya, yb = y.iloc[tr_idx], y.iloc[te_idx]

    thr_map = inner_split_thresholds(tr_idx, seed=fold_id)

    for name, fn in MODELS.items():
        p_te, _ = fn(Xa, ya, Xb)                     # final fit on full train fold
        fold_records[name].append(fold_metrics(yb, p_te, thr_map[name]))
    print(f"fold {fold_id}/{N_SPLITS * N_REPEATS} done")

# ---------------------------------------------------------
# 10. Full metric summary: mean [95% CI lower, upper]
# ---------------------------------------------------------
metric_names = ["F1_class0", "F1_class1", "F1_macro", "Sensitivity",
                "Specificity", "Precision_1", "Accuracy", "ROC_AUC"]

summary_rows, numeric_rows = [], []
for name, recs in fold_records.items():
    dfm = pd.DataFrame(recs)
    row = {"Model": name}
    for mname in metric_names:
        m, lo, hi = mean_ci(dfm[mname])
        row[mname] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        numeric_rows.append({"Model": name, "Metric": mname,
                             "Mean": m, "CI_lower": lo, "CI_upper": hi})
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows).set_index("Model")
print(f"\n=== Repeated {N_SPLITS}-fold CV x{N_REPEATS}: mean [95% CI lower, upper] ===")
print(summary.T.to_string())

ci_df = pd.DataFrame(numeric_rows)
ci_df.to_csv("model_metrics_ci.csv", index=False)

# ---------------------------------------------------------
# 11. RESULT TABLE -> result.csv
# ---------------------------------------------------------
def fmt(series):
    m, lo, hi = mean_ci(series)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

result_rows = []
for name, recs in fold_records.items():
    dfm = pd.DataFrame(recs)
    result_rows.append({
        "method": name,
        "95%CI mean [lower,upper]": fmt(dfm["F1_class1"]),
        "F1(1)": fmt(dfm["F1_class1"]),
        "F1(0)": fmt(dfm["F1_class0"]),
        "Sensitivity": fmt(dfm["Sensitivity"]),
        "Specificity": fmt(dfm["Specificity"]),
        "ROC_AUC mean [lower,upper]": fmt(dfm["ROC_AUC"]),
    })

result = pd.DataFrame(result_rows)
result.to_csv("result.csv", index=False, encoding="utf-8-sig")
print("\n=== result.csv ===")
print(result.to_string(index=False))

# ---------------------------------------------------------
# 12. Hold-out test set: bootstrap 95% CI
#     Graph/features built from the training split only.
# ---------------------------------------------------------
all_idx = np.arange(len(df))
tr_idx_h, te_idx_h = train_test_split(
    all_idx, test_size=0.3, stratify=y, random_state=42)

X_tr, X_te, G_train, gf_train = build_features(tr_idx_h, te_idx_h)
y_tr, y_te = y.iloc[tr_idx_h], y.iloc[te_idx_h]

thr_map_h = inner_split_thresholds(tr_idx_h, seed=7)

fitted, test_proba, test_thr = {}, {}, {}
for name, fn in MODELS.items():
    test_thr[name] = thr_map_h[name]
    test_proba[name], fitted[name] = fn(X_tr, y_tr, X_te)

def bootstrap_ci(y_true, proba, thr, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); proba = np.asarray(proba)
    n = len(y_true)
    keys = ["F1_class0", "F1_class1", "Sensitivity", "Specificity", "ROC_AUC"]
    out = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y_true[idx], proba[idx]
        if len(np.unique(yb)) < 2:
            continue
        pred = (pb >= thr).astype(int)
        f = f1_score(yb, pred, average=None, labels=[0, 1], zero_division=0)
        sens, spec = sens_spec(yb, pred)
        out["F1_class0"].append(f[0])
        out["F1_class1"].append(f[1])
        out["Sensitivity"].append(sens)
        out["Specificity"].append(spec)
        out["ROC_AUC"].append(roc_auc_score(yb, pb))
    return {k: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
            for k, v in out.items()}

boot_rows = []
for name in MODELS:
    b = bootstrap_ci(y_te, test_proba[name], test_thr[name])
    row = {"Model": name, "Threshold": round(float(test_thr[name]), 3)}
    for k, (m, lo, hi) in b.items():
        row[k] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
    boot_rows.append(row)

print("\n=== Hold-out test set: bootstrap mean [95% CI lower, upper] ===")
print(pd.DataFrame(boot_rows).set_index("Model").T.to_string())

for name in MODELS:
    pred = (test_proba[name] >= test_thr[name]).astype(int)
    print(f"\n{name} confusion matrix:\n", confusion_matrix(y_te, pred))

# ---------------------------------------------------------
# 13. Paired t-test on per-fold F1_class1 (same folds for every model)
# ---------------------------------------------------------
names = list(MODELS)
print("\n=== Paired t-test on per-fold F1_class1 ===")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a = pd.DataFrame(fold_records[names[i]])["F1_class1"].values
        b = pd.DataFrame(fold_records[names[j]])["F1_class1"].values
        t, p = stats.ttest_rel(a, b)
        m, lo, hi = mean_ci(a - b)
        print(f"{names[i]} - {names[j]}: diff={m:+.3f} [{lo:+.3f}, {hi:+.3f}], p={p:.4f}")

# ---------------------------------------------------------
# 14. Plots: class-wise F1 / sensitivity / specificity with CI, and ROC
#     (feature importance, SHAP and coefficient plots intentionally removed)
# ---------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(17, 6))

plot_metrics = ["F1_class0", "F1_class1", "Sensitivity", "Specificity"]
plot_labels  = ["F1 class 0", "F1 class 1", "Sensitivity", "Specificity"]
n_models = len(MODELS)
width = 0.8 / n_models
xpos = np.arange(len(plot_metrics))
for k, name in enumerate(MODELS):
    sub = ci_df[(ci_df.Model == name) & (ci_df.Metric.isin(plot_metrics))]
    sub = sub.set_index("Metric").loc[plot_metrics]
    err = np.vstack([sub.Mean - sub.CI_lower, sub.CI_upper - sub.Mean])
    ax[0].bar(xpos + k * width, sub.Mean, width, yerr=err, capsize=3, label=name)
ax[0].set_xticks(xpos + width * (n_models - 1) / 2)
ax[0].set_xticklabels(plot_labels)
ax[0].set_ylim(0, 1.05)
ax[0].set_title("F1, sensitivity, specificity: mean with 95% CI (repeated CV)")
ax[0].legend(fontsize=8)

for name, p in test_proba.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    ax[1].plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(y_te, p):.3f}")
ax[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
ax[1].set_title("ROC (hold-out test set)")
ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("model_comparison_ci.png", dpi=150)
plt.show()

# ---------------------------------------------------------
# 15. Risk ranking (average of all models) on the HOLD-OUT test set
#     (training rows are excluded to avoid in-sample predictions)
# ---------------------------------------------------------
out = pd.DataFrame({
    "glm_std_risk": test_proba["GLM-Standard"],
    "glm_bal_risk": test_proba["GLM-Balanced"],
    "rf_risk":      test_proba["RandomForest"],
    "xgb_risk":     test_proba["XGBoost"],
    "cat_risk":     test_proba["CatBoost"],
    "actual":       y_te.values,
}, index=y_te.index)
risk_cols = ["glm_std_risk", "glm_bal_risk", "rf_risk", "xgb_risk", "cat_risk"]
out["avg_risk"] = out[risk_cols].mean(axis=1)
print("\nTop 10 highest-risk test records (average of all models):")
print(out.sort_values("avg_risk", ascending=False).head(10).round(3))

# ---------------------------------------------------------
# 16. What-if: remove the most central node (TRAIN graph only)
# ---------------------------------------------------------
if len(gf_train) > 3:
    top_node = gf_train["betweenness"].idxmax()
    print(f"\nMost central node: {top_node}")
    H = G_train.copy()
    sources = [n for n in H if H.in_degree(n) == 0]
    sinks   = [n for n in H if H.out_degree(n) == 0]
    if sources and sinks:
        for s in sources: H.add_edge("SRC", s, capacity=1e12)
        for t in sinks:   H.add_edge(t, "SNK", capacity=1e12)
        base, _ = nx.maximum_flow(H, "SRC", "SNK")
        if top_node in H:
            H.remove_node(top_node)
            new, _ = nx.maximum_flow(H, "SRC", "SNK")
            if base > 0:
                print(f"Max-flow {base:.1f} -> {new:.1f} "
                      f"({100*(base-new)/base:.1f}% drop)")

# ---------------------------------------------------------
# 17. Draw the directed supply chain graph -> chain.png
#     Node size = PageRank, node colour = betweenness,
#     edge width = capacity, articulation points = red outline.
#     Every node is labelled with its name.
#     Uses the TRAIN graph only (no leakage).
# ---------------------------------------------------------
def draw_supply_chain(G, gf, path="chain.png", max_nodes=60, max_label_len=18):
    if G.number_of_nodes() == 0:
        print("Graph is empty: nothing to draw.")
        return

    # Keep the plot readable: show the top nodes by PageRank only
    if G.number_of_nodes() > max_nodes:
        keep = gf["pagerank"].sort_values(ascending=False).head(max_nodes).index
        Gp = G.subgraph(keep).copy()
    else:
        Gp = G.copy()
    gfp = gf.reindex(Gp.nodes).fillna(0)

    fig, ax = plt.subplots(figsize=(20, 15))
    pos = nx.spring_layout(Gp, k=2.0 / np.sqrt(max(Gp.number_of_nodes(), 1)),
                           seed=42, weight="capacity")

    # Node size from PageRank, colour from betweenness
    pr = gfp["pagerank"].values
    sizes = 600 + 3000 * (pr - pr.min()) / (np.ptp(pr) + 1e-12)
    bw = gfp["betweenness"].values
    norm = Normalize(vmin=bw.min(), vmax=bw.max() + 1e-12)
    colors = cm.viridis(norm(bw))
    edge_colors = ["red" if a == 1 else "black" for a in gfp["is_articulation"]]

    # Edge width from capacity
    caps = np.array([d["capacity"] for _, _, d in Gp.edges(data=True)])
    if len(caps):
        widths = 0.5 + 4.0 * (caps - caps.min()) / (np.ptp(caps) + 1e-12)
    else:
        widths = 1.0

    nx.draw_networkx_edges(Gp, pos, ax=ax, width=widths, edge_color="gray",
                           alpha=0.6, arrows=True, arrowsize=15,
                           arrowstyle="-|>", connectionstyle="arc3,rad=0.08",
                           node_size=sizes)
    nx.draw_networkx_nodes(Gp, pos, ax=ax, node_size=sizes, node_color=colors,
                           edgecolors=edge_colors, linewidths=2)

    # Node names: shortened if long, drawn in a white box on top of the node
    labels = {n: (str(n) if len(str(n)) <= max_label_len
                  else str(n)[:max_label_len - 1] + "…")
              for n in Gp.nodes}
    nx.draw_networkx_labels(
        Gp, pos, labels=labels, ax=ax, font_size=10, font_weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))

    sm_ = cm.ScalarMappable(norm=norm, cmap="viridis")
    sm_.set_array([])
    cbar = fig.colorbar(sm_, ax=ax, shrink=0.6)
    cbar.set_label("Betweenness centrality")

    ax.set_title(f"Directed supply chain graph "
                 f"({Gp.number_of_nodes()} nodes, {Gp.number_of_edges()} edges)\n"
                 "node size = PageRank, edge width = capacity, "
                 "red outline = articulation point")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Supply chain graph saved to {path}")

draw_supply_chain(G_train, gf_train, "chain.png")