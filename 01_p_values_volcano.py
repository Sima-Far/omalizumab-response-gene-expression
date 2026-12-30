# %% [markdown]
# # Step 1 — P-values and volcano plot
# Compare gene values between responders and non-responders using the independent two-sample t-test. Save raw and adjusted p-values and plot the full cohort. Create the development/validation split before feature selection.

# %% Imports
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import train_test_split
from analysis_inputs import read_subject_data, read_response, participant_id

# %% [markdown]
# ## Input datasets
# Gene matrix CSV: one row per gene; ID (or gene) followed by participant columns. Values may be TopMD heights or precomputed log2 fold changes. Response CSV: SUBJID and response_char (responder/superresponder, non-responder). Original label "0" is excluded. Optional validation CSV: SUBJID of previously held-out participants.

# %% File paths and parameters
GENE_FILE = Path("data/TopMD_heights_change.csv")
GENE_COLUMN = "ID"  # Change to "gene" if required.
RESPONSE_FILE = Path("data/response.csv")
VALIDATION_IDS_FILE = None  # Or Path("data/validation_ids.csv") to reuse the paper split.
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# %% Load and split data
df_reg = read_subject_data(GENE_FILE, RESPONSE_FILE, GENE_COLUMN)
df_reg = df_reg.sort_values("response_char", kind="stable").reset_index(drop=True)
df_response = read_response(RESPONSE_FILE)

# The original split is stratified by response, 80% development and 20% validation.
if VALIDATION_IDS_FILE is None:
    _, validation_labels = train_test_split(
        df_response, test_size=0.2, stratify=df_response["response_char"], random_state=2)
    validation_list = validation_labels["SUBJID"]
else:
    validation_list = pd.read_csv(VALIDATION_IDS_FILE, dtype={"SUBJID": str})["SUBJID"].map(participant_id)

validation_data_set = df_reg[df_reg["SUBJID"].isin(validation_list)].copy()
train_test_set = df_reg[~df_reg["SUBJID"].isin(validation_list)].copy()
if train_test_set["response_char"].nunique() != 2 or validation_data_set["response_char"].nunique() != 2:
    raise ValueError("Both datasets must contain responders and non-responders.")

train_test_set.to_csv(OUTPUT_DIR / "development.csv", index=False)
validation_data_set.to_csv(OUTPUT_DIR / "validation.csv", index=False)
validation_list.to_frame(name="SUBJID").to_csv(OUTPUT_DIR / "validation_ids.csv", index=False)

# %% [markdown]
# ## Calculate p-values
# Use the original mean difference (responder minus non-responder), equal-variance t-test and Benjamini–Hochberg correction. Full-cohort p-values are descriptive only; development-only p-values are used for feature selection.

# %% Functions
def prepare_gene_groups(subject_data):
    df = subject_data.set_index("SUBJID").drop(columns="response_char").T
    labels = subject_data.set_index("SUBJID")["response_char"]
    df.columns = [f"{col}_{'superresponder' if labels[col] == 1 else 'non-responder'}"
                  for col in df.columns]
    return df.rename_axis("ID").reset_index()

def calculate_p_val_padjust(data_topmd):
    df=data_topmd.copy()
    # Calculate mean values for non-responder and superresponder columns
    columns = df.columns

    non_responder_cols = [col for col in columns if col.endswith('_non-responder')]
    superresponder_cols = [col for col in columns if col.endswith('_superresponder')]

    # Ensure all values are numeric, coercing non-numeric values to NaN
    df[non_responder_cols] = df[non_responder_cols].apply(pd.to_numeric, errors='coerce')
    df[superresponder_cols] = df[superresponder_cols].apply(pd.to_numeric, errors='coerce')

    # Calculate mean values for non-responder and superresponder columns
    df['mean_nonresponder'] = df[non_responder_cols].mean(axis=1)
    df['mean_superresponder'] = df[superresponder_cols].mean(axis=1)

    # Calculate the difference between the means
    df['dif'] = df['mean_superresponder'] - df['mean_nonresponder']

    # Calculate p-values
    p_values = []
    for idx, row in df.iterrows():
        non_responder_values =row[non_responder_cols].dropna().to_numpy(dtype=float)
        superresponder_values = row[superresponder_cols].dropna().to_numpy(dtype=float)
        if len(non_responder_values) >= 2 and len(superresponder_values) >= 2:
            t_stat, p_val = ttest_ind(non_responder_values, superresponder_values)    #ttest
        else:
            p_val = np.nan  # Insufficient data for a t-test
        p_values.append(p_val)

    df['p_val'] = p_values

    # Benjamini-Hochberg correction for genes with valid p-values
    valid = df["p_val"].notna()
    df["p_adj"] = np.nan
    if valid.any():
        df.loc[valid, "p_adj"] = multipletests(df.loc[valid, "p_val"], method="fdr_bh")[1]

    # Plot raw p-values because the thresholds below are raw p-value thresholds.
    df["negative_log_pval"] = -np.log10(df["p_val"].clip(lower=np.finfo(float).tiny))
    return df

# %% Calculate and save p-values
df_tmd = prepare_gene_groups(df_reg)
df_tmdp = calculate_p_val_padjust(df_tmd)
df_tmd_sorted = df_tmdp.sort_values("p_val").reset_index(drop=True)
df_tmd_sorted.to_csv(OUTPUT_DIR / "p_values_full_cohort.csv", index=False)

development_p = calculate_p_val_padjust(prepare_gene_groups(train_test_set))
development_p.sort_values("p_val").to_csv(OUTPUT_DIR / "p_values_development.csv", index=False)

# %% [markdown]
# ## Volcano plot
# X-axis: difference of group means. Y-axis: negative log10 of raw p-values. The original highlighted genes and annotation thresholds are retained; change the optional gene list for other datasets.

# %% Plot volcano
df1= df_tmdp.copy()
top_100 = df1.nsmallest(100, 'p_val')

threshold1 = 0.05
threshold2 = 0.001

# Create the scatter plot
fig = plt.figure(figsize=(8, 8))

# Plot points based on p-value and 'dif' conditions
# Points with p_val <= 0.001
below_threshold2 = df1[df1['p_val'] <= 0.001]
print(len(below_threshold2))
sizes_below_threshold2 = np.log10(below_threshold2['negative_log_pval']) * 300  # Scale factor for visualization
plt.scatter(below_threshold2['dif'], below_threshold2['negative_log_pval'], color='#1B4D3E', alpha=1, edgecolor='white', marker='o', label=f'p_val <= 0.001', s=sizes_below_threshold2)

# Points with 0.001 < p_val <= 0.05
below_threshold = df1[(df1['p_val'] > 0.001) & (df1['p_val'] <= threshold1)]
print(len(below_threshold))
sizes_below_threshold = np.log10(below_threshold['negative_log_pval']) * 200  # Scale factor for visualization
plt.scatter(below_threshold['dif'], below_threshold['negative_log_pval'], color='green', alpha=0.7, edgecolor='white', marker='o', label=f'0.001 < p_val <= {threshold1}', s=sizes_below_threshold)

# Points with p_val > 0.05
above_threshold = df1[df1['p_val'] > threshold1]
plt.scatter(above_threshold['dif'], above_threshold['negative_log_pval'], color='gray', alpha=0.7, edgecolor='white', marker='o', label=f'p_val > {threshold1}', s=25)

# Add vertical and horizontal lines
plt.axhline(y=-np.log10(threshold1), color='black', linestyle='--', label=f'p_val = {threshold1}')
plt.axhline(y=-np.log10(threshold2), color='black', linestyle='dotted', label=f'p_val = {threshold2}')

# Add annotations for points with p_val < 0.05
#response exacer group 1
list_genes_to_use= ['CLEC12A',
 'CDKN2C',
 'CUL4A',
 'ATP8A2',
 'MSANTD1',
 'ZNF324B',
 'STK33',
 'EPHB3',
 'JAKMIP3',
 'PPDPF',
 'FIS1',
 'SORCS3',
 'SSB',
 'TNNT3',
 'ADORA3',
 'ZBTB11',
 'PAFAH2',
 'KCTD13',
 'FTCDNL1',
 'BORCS8-MEF2B',
 'H2BC15',
 'ZKSCAN8']

texts = []

for i in below_threshold2.index:
    texts.append(plt.text(df1.loc[i, 'dif'], df1.loc[i, 'negative_log_pval'], df1.loc[i, 'ID'], fontsize=10))

for i in below_threshold.index:
    if df1.loc[i, 'dif'] < -1 or df1.loc[i, 'dif'] > 0.5:
        texts.append(plt.text(df1.loc[i, 'dif'], df1.loc[i, 'negative_log_pval'], df1.loc[i, 'ID'], fontsize=10))

existing_gene_ids = {t.get_text() for t in texts}

for i in top_100.index:
    x = top_100.loc[i, 'dif']
    y = top_100.loc[i, 'negative_log_pval']
    gene_id = top_100.loc[i, 'ID']

    if gene_id in list_genes_to_use and gene_id not in existing_gene_ids:
        texts.append(plt.text(x, y, gene_id, fontsize=10))
if texts:
    adjust_text(texts, arrowprops=dict(arrowstyle="->", color="gray", lw=0.5),
            expand=(1.8, 1.8), force_text=0.9, force_static=0.5, iter_lim=100)
plt.xlabel("Difference in mean gene value (responders − non-responders)")
plt.ylabel("−log10(raw p-value)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "volcano_plot.jpg", dpi=300)
plt.show()
