
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster import hierarchy
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

OUT = "analysis_output"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")
COLORS = {"Control": "#3b7dd8", "Treated": "#d8533b"}

# ------------------------------------------------------------------ 1. LOAD
expr = pd.read_csv("microarray_expression.csv", index_col="probe_id")
meta = pd.read_csv("microarray_sample_metadata.csv", index_col="sample_id")
genes = expr.pop("gene_symbol")
meta = meta.loc[expr.columns]            # make sure the order matches
print(f"Loaded {expr.shape[0]} probes x {expr.shape[1]} samples")

# ------------------------------------------------------------------ 2. QC
n_missing = int(expr.isna().sum().sum())
print(f"Missing values: {n_missing} ({n_missing / expr.size:.2%})")

# Drop probes with too many missing values, impute the rest with row mean
keep = expr.isna().mean(axis=1) <= 0.2
expr = expr[keep]
genes = genes[keep]
expr = expr.apply(lambda r: r.fillna(r.mean()), axis=1)

# Sample-level QC: distribution of intensities per sample
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
long = expr.melt(var_name="sample", value_name="log2_expr")
long["group"] = long["sample"].map(meta["group"])
sns.boxplot(data=long, x="sample", y="log2_expr", hue="group",
            palette=COLORS, dodge=False, ax=ax[0], fliersize=1)
ax[0].set_title("Intensity distribution per sample")
ax[0].tick_params(axis="x", rotation=90)
ax[0].legend(title="")
for s in expr.columns:
    sns.kdeplot(expr[s], ax=ax[1], color=COLORS[meta.loc[s, "group"]], lw=0.8, alpha=0.7)
ax[1].set_title("Density of expression values")
ax[1].set_xlabel("log2 expression")
plt.tight_layout()
plt.savefig(f"{OUT}/01_qc_distributions.png", dpi=150)
plt.close()

# Sample correlation heatmap
corr = expr.corr()
plt.figure(figsize=(8, 7))
ann = meta["group"].map(COLORS)
sns.clustermap(corr, cmap="vlag", center=corr.values.mean(),
               row_colors=ann, col_colors=ann, figsize=(8, 8),
               cbar_kws={"label": "Pearson r"})
plt.savefig(f"{OUT}/02_sample_correlation.png", dpi=150)
plt.close("all")

# ------------------------------------------------------------------ 3. PCA
pca = PCA(n_components=5)
pcs = pca.fit_transform(expr.T.values)
pc_df = pd.DataFrame(pcs[:, :5], index=expr.columns,
                     columns=[f"PC{i+1}" for i in range(5)]).join(meta)
var = pca.explained_variance_ratio_ * 100
print("PCA variance explained (%):", np.round(var, 1))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=pc_df, x="PC1", y="PC2", hue="group", style="batch",
                palette=COLORS, s=110, ax=ax[0])
ax[0].set_xlabel(f"PC1 ({var[0]:.1f}%)")
ax[0].set_ylabel(f"PC2 ({var[1]:.1f}%)")
ax[0].set_title("PCA - coloured by group, shape = batch")
ax[0].legend(loc="center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
ax[1].bar(range(1, 6), var, color="#555")
ax[1].set_xlabel("Principal component")
ax[1].set_ylabel("% variance explained")
ax[1].set_title("Scree plot")
plt.tight_layout()
plt.savefig(f"{OUT}/03_pca.png", dpi=150)
plt.close()

# Which PCs associate with group / batch?
pc_assoc = []
for pc in ["PC1", "PC2", "PC3"]:
    g = stats.ttest_ind(pc_df.loc[pc_df.group == "Treated", pc],
                        pc_df.loc[pc_df.group == "Control", pc]).pvalue
    b = stats.ttest_ind(pc_df.loc[pc_df.batch == "A", pc],
                        pc_df.loc[pc_df.batch == "B", pc]).pvalue
    pc_assoc.append((pc, g, b))
pc_assoc = pd.DataFrame(pc_assoc, columns=["PC", "p_group", "p_batch"])
print("\nPC association (t-test p-values):\n", pc_assoc.round(4).to_string(index=False))

# ------------------------------------------------------------------ 4. DIFFERENTIAL EXPRESSION
ctrl = expr.loc[:, meta.group == "Control"]
treat = expr.loc[:, meta.group == "Treated"]

t, p = stats.ttest_ind(treat, ctrl, axis=1, equal_var=False)
res = pd.DataFrame({
    "gene": genes,
    "mean_control": ctrl.mean(axis=1),
    "mean_treated": treat.mean(axis=1),
    "log2FC": treat.mean(axis=1) - ctrl.mean(axis=1),
    "t_stat": t,
    "p_value": p,
})
res["FDR"] = multipletests(res.p_value, method="fdr_bh")[1]
res["neg_log10_p"] = -np.log10(res.p_value)

FDR_CUT, FC_CUT = 0.05, 1.0
res["significant"] = (res.FDR < FDR_CUT) & (res.log2FC.abs() > FC_CUT)
res["direction"] = np.where(~res.significant, "NS",
                            np.where(res.log2FC > 0, "Up", "Down"))
res = res.sort_values("p_value")
res.to_csv(f"{OUT}/differential_expression_results.csv")

n_up = int((res.direction == "Up").sum())
n_down = int((res.direction == "Down").sum())
print(f"\nSignificant genes (FDR<{FDR_CUT}, |log2FC|>{FC_CUT}): "
      f"{n_up + n_down}  (up={n_up}, down={n_down})")

# p-value histogram (calibration check)
plt.figure(figsize=(6, 4))
plt.hist(res.p_value, bins=40, color="#666", edgecolor="white")
plt.xlabel("p-value")
plt.ylabel("Number of genes")
plt.title("p-value distribution")
plt.tight_layout()
plt.savefig(f"{OUT}/04_pvalue_histogram.png", dpi=150)
plt.close()

# Volcano plot
dir_col = {"Up": "#d8533b", "Down": "#3b7dd8", "NS": "#bbbbbb"}
plt.figure(figsize=(8, 6))
for d, c in dir_col.items():
    s = res[res.direction == d]
    plt.scatter(s.log2FC, s.neg_log10_p, s=14, c=c, alpha=0.8,
                label=f"{d} ({len(s)})", edgecolors="none")
plt.axvline(FC_CUT, ls="--", c="grey", lw=0.8)
plt.axvline(-FC_CUT, ls="--", c="grey", lw=0.8)
top = res[res.significant].head(10)
for _, r in top.iterrows():
    plt.annotate(r.gene, (r.log2FC, r.neg_log10_p), fontsize=7,
                 xytext=(3, 3), textcoords="offset points")
plt.xlabel("log2 fold change (Treated vs Control)")
plt.ylabel("-log10 p-value")
plt.title("Volcano plot")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/05_volcano.png", dpi=150)
plt.close()

# MA plot
plt.figure(figsize=(8, 5))
avg = (res.mean_control + res.mean_treated) / 2
for d, c in dir_col.items():
    m = res.direction == d
    plt.scatter(avg[m], res.log2FC[m], s=12, c=c, alpha=0.8, edgecolors="none")
plt.axhline(0, c="k", lw=0.8)
plt.xlabel("Mean expression (A)")
plt.ylabel("log2 fold change (M)")
plt.title("MA plot")
plt.tight_layout()
plt.savefig(f"{OUT}/06_ma_plot.png", dpi=150)
plt.close()

# ------------------------------------------------------------------ 5. HEATMAP + CLUSTERING
sig_ids = res[res.significant].index
if len(sig_ids) > 1:
    mat = expr.loc[sig_ids]
    z = mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1), axis=0)
    col_colors = meta.loc[z.columns, "group"].map(COLORS)
    cg = sns.clustermap(z, cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5,
                        col_colors=col_colors, yticklabels=False,
                        figsize=(9, 10), cbar_kws={"label": "row z-score"})
    cg.fig.suptitle(f"Heatmap of {len(sig_ids)} significant genes", y=1.0)
    cg.savefig(f"{OUT}/07_heatmap_significant.png", dpi=150)
    plt.close("all")

    # Does unsupervised clustering recover the groups?
    link = hierarchy.linkage(z.T.values, method="ward")
    clusters = hierarchy.fcluster(link, t=2, criterion="maxclust")
    ct = pd.crosstab(meta.loc[z.columns, "group"], clusters)
    print("\nHierarchical clustering (k=2) vs true group:\n", ct)

# Top 20 genes table figure-like print
print("\nTop 10 genes by p-value:")
print(res.head(10)[["gene", "log2FC", "p_value", "FDR", "direction"]]
      .round(4).to_string())

# Boxplots for top 6 genes
top6 = res.head(6)
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, (pid, r) in zip(axes.ravel(), top6.iterrows()):
    d = pd.DataFrame({"expr": expr.loc[pid], "group": meta.loc[expr.columns, "group"]})
    sns.boxplot(data=d, x="group", y="expr", hue="group", legend=False, palette=COLORS, ax=ax, width=0.5)
    sns.stripplot(data=d, x="group", y="expr", color="k", size=3, ax=ax)
    ax.set_title(f"{r.gene} ({pid})\nlog2FC={r.log2FC:.2f}, FDR={r.FDR:.1e}", fontsize=9)
    ax.set_xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/08_top_genes_boxplots.png", dpi=150)
plt.close()

# ------------------------------------------------------------------ 6. VALIDATION VS ANSWER KEY
if os.path.exists("microarray_truth_DE_genes.csv"):
    truth = pd.read_csv("microarray_truth_DE_genes.csv", index_col="probe_id")
    called = set(res[res.significant].index)
    true_set = set(truth.index)
    tp = len(called & true_set)
    fp = len(called - true_set)
    fn = len(true_set - called)
    tn = len(res) - tp - fp - fn
    sens = tp / (tp + fn)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    spec = tn / (tn + fp)
    print(f"\nValidation vs ground truth: TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Sensitivity={sens:.2%}  Precision={prec:.2%}  Specificity={spec:.2%}")

    # estimated vs true fold change
    cmp_ = truth.join(res[["log2FC"]], how="inner")
    r_val = np.corrcoef(cmp_.true_log2FC, cmp_.log2FC)[0, 1]
    plt.figure(figsize=(5.5, 5))
    plt.scatter(cmp_.true_log2FC, cmp_.log2FC, s=18, c="#444")
    lim = [cmp_.true_log2FC.min() - 0.3, cmp_.true_log2FC.max() + 0.3]
    plt.plot(lim, lim, "r--", lw=1)
    plt.xlabel("True log2FC")
    plt.ylabel("Estimated log2FC")
    plt.title(f"Fold-change recovery (r = {r_val:.3f})")
    plt.tight_layout()
    plt.savefig(f"{OUT}/09_fold_change_recovery.png", dpi=150)
    plt.close()
    print(f"Correlation of estimated vs true log2FC: r={r_val:.3f}")

    missed = truth.loc[sorted(true_set - called)]
    missed.to_csv(f"{OUT}/missed_true_genes.csv")
    print("Missed genes (smallest effects expected):")
    print(missed.sort_values("true_log2FC", key=abs).head(10).to_string())

print(f"\nAll outputs saved in ./{OUT}/")
