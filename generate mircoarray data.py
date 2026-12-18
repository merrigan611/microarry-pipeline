import numpy as np
import pandas as pd
from scipy import stats


rng = np.random.default_rng(42)

n_genes, n_ctrl, n_treat = 1000, 10, 10
samples = [f"Control_{i+1}" for i in range(n_ctrl)] + [f"Treated_{i+1}" for i in range(n_treat)]
probes = [f"PROBE_{i+1:05d}" for i in range(n_genes)]

real_genes = ["TP53", "BRCA1", "BRCA2", "EGFR", "MYC", "KRAS", "PTEN", "AKT1", "CDK4", "CDKN2A",
              "RB1", "VEGFA", "IL6", "TNF", "STAT3", "MAPK1", "JUN", "FOS", "BCL2", "CASP3"]
symbols = real_genes + [f"GENE{i+1}" for i in range(n_genes - len(real_genes))]

# Baseline log2 expression (typical 4-14 range), gene-specific mean + noise
base = rng.normal(8, 2, n_genes).clip(3, 14)
expr = base[:, None] + rng.normal(0, 0.4, (n_genes, n_ctrl + n_treat))

# 100 differentially expressed genes (60 up, 40 down) in the treated group
de_idx = rng.choice(n_genes, 100, replace=False)
lfc = np.concatenate([rng.uniform(1.0, 3.0, 60), -rng.uniform(1.0, 3.0, 40)])
expr[de_idx, n_ctrl:] += lfc[:, None]

# Mild batch effect + a few missing values
batch = np.array(["A", "B"] * 10)
expr[:, batch == "B"] += 0.15
mask = rng.random(expr.shape) < 0.005
expr[mask] = np.nan

df = pd.DataFrame(expr.round(4), columns=samples)
df.insert(0, "gene_symbol", symbols)
df.insert(0, "probe_id", probes)
df.to_csv("microarray_expression.csv", index=False)

meta = pd.DataFrame({
    "sample_id": samples,
    "group": ["Control"] * n_ctrl + ["Treated"] * n_treat,
    "batch": batch,
    "age": rng.integers(35, 75, 20),
    "sex": rng.choice(["M", "F"], 20),
})
meta.to_csv("microarray_sample_metadata.csv", index=False)

truth = pd.DataFrame({
    "probe_id": np.array(probes)[de_idx],
    "gene_symbol": np.array(symbols)[de_idx],
    "true_log2FC": lfc.round(3),
})
truth.to_csv("microarray_truth_DE_genes.csv", index=False)

print(df.shape, int(df.isna().sum().sum()), "missing values")


ctrl = df[samples[:n_ctrl]].to_numpy()
treat = df[samples[n_ctrl:]].to_numpy()

t_stat, p_val = stats.ttest_ind(treat, ctrl, axis=1, equal_var=False, nan_policy="omit")

results = pd.DataFrame({
    "probe_id": df["probe_id"],
    "gene_symbol": df["gene_symbol"],
    "log2FC": np.nanmean(treat, axis=1) - np.nanmean(ctrl, axis=1),
    "p_value": p_val,
}).set_index("probe_id")

# Correct for testing 1000 genes (Benjamini-Hochberg FDR)
results["adj_p"] = stats.false_discovery_control(results["p_value"].fillna(1))

# Detected DE genes
signalfx = results[(results["adj_p"] < 0.05) & (results["log2FC"].abs() > 1)]

# --- Compare against the ground truth ---
truth = pd.read_csv("microarray_truth_DE_genes.csv", index_col="probe_id")
print("Recovered:", signalfx.index.isin(truth.index).sum(), "/", len(truth))
print("False positives:", (~signalfx.index.isin(truth.index)).sum())