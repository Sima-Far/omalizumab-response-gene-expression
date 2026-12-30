# %% [markdown]
# # Step 7 — Gene class-imbalance sensitivity
# Check whether unequal numbers of responders and non-responders affect gene–response coefficients. Compare logistic regression on the full available cohort to 2,000 repeated equal-sized subsamples.

# %% Imports
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from analysis_inputs import read_subject_data

# %% [markdown]
# ## Input datasets
# TopMD heights or precomputed log2 fold changes: ID (or gene) plus participant columns. Response CSV: SUBJID, response_char. Change and baseline use separate gene matrices and lists; change PERIOD to switch. No clinical covariates are required for this analysis. The source analysis adjusted for no covariates.

# %% Input paths and genes
PERIOD = "change"  # Change to "baseline" to run the baseline gene analysis.
GENE_COLUMN = "ID"
GENE_FILE = Path(f"data/TopMD_heights_{PERIOD}.csv")
RESPONSE_FILE = Path("data/response.csv")
OUTPUT_DIR = Path("results") / PERIOD
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

change_genes = ['TNNT3', 'BORCS8-MEF2B', 'ZNF804A', 'PHF7', 'CDKN2C', 'FIS1', 'TRA2A', 'OSBPL5', 'TMEM163', 'LILRA2', 'ZBTB11', 'ABCC4']
baseline_genes = ['LRMDA', 'KBTBD4', 'MYCBPAP', 'JAKMIP3', 'ABCC4', 'CA4']
list_genes_con = change_genes if PERIOD == "change" else baseline_genes

N_ITER = 2000
df_reg = read_subject_data(GENE_FILE, RESPONSE_FILE, GENE_COLUMN)

# %% [markdown]
# ## Balanced subsampling
# For each gene, fit response ~ gene_value to the full cohort. Repeatedly sample the same number of participants from each response class without replacement. Compare median beta, empirical 95% interval, sign agreement and proportion of p-values below 0.05. Use the original random seed of 42.

# %% Original class balance function
def balanced_logistic_sensitivity(
    df,
    predictor,
    covariates=None,
    n_iter=2000,
    random_state=42
):
    """
    Sensitivity analysis for class imbalance.

    Repeatedly undersamples the majority response class so that
    responders and non-responders have equal sample sizes.

    Parameters
    ----------
    df : DataFrame
        Subject-level dataframe.

    predictor : str
        Main predictor, "gene_value".

    covariates : list of str, optional
        Formula terms such as:
        ["age", "C(Sex)", "C(smoking)"]

    n_iter : int
        Number of balanced resampling iterations.

    random_state : int
        Random seed.

    Returns
    -------
    summary : dict
        Summary statistics.

    coef_df : DataFrame
        Coefficient from every successful iteration.
    """

    if covariates is None:
        covariates = []

    # ------------------------------------------
    # Construct formula
    # ------------------------------------------

    formula_terms = [predictor] + covariates

    formula = (
        "response_char ~ "
        + " + ".join(formula_terms)
    )

    # ------------------------------------------
    # Columns required for complete cases
    # ------------------------------------------

    required_cols = [
        "response_char",
        predictor
    ]

    # Need raw column names for categorical variables
    for cov in covariates:

        if cov.startswith("C("):
            raw_col = (
                cov.replace("C(", "")
                .replace(")", "")
            )
        else:
            raw_col = cov

        required_cols.append(raw_col)

    data = (
        df[required_cols]
        .dropna()
        .copy()
    )

    # ------------------------------------------
    # Separate response groups
    # ------------------------------------------

    group_0 = data[
        data["response_char"] == 0
    ]

    group_1 = data[
        data["response_char"] == 1
    ]

    n0 = len(group_0)
    n1 = len(group_1)

    n_balanced = min(n0, n1)

    print("Available group 0:", n0)
    print("Available group 1:", n1)
    print("Per group in balanced samples:", n_balanced)

    # ------------------------------------------
    # Full cohort model
    # ------------------------------------------

    full_model = smf.logit(
        formula,
        data=data
    ).fit(disp=False)

    full_beta = (
        full_model.params[predictor]
    )

    full_p = (
        full_model.pvalues[predictor]
    )

    full_or = np.exp(full_beta)

    # ------------------------------------------
    # Balanced resampling
    # ------------------------------------------

    rng = np.random.default_rng(
        random_state
    )

    balanced_results = []

    for i in range(n_iter):

        try:

            # Sample both groups to equal size
            idx_0 = rng.choice(
                group_0.index,
                size=n_balanced,
                replace=False
            )

            idx_1 = rng.choice(
                group_1.index,
                size=n_balanced,
                replace=False
            )

            balanced_df = pd.concat([
                group_0.loc[idx_0],
                group_1.loc[idx_1]
            ])

            model = smf.logit(
                formula,
                data=balanced_df
            ).fit(disp=False)

            beta = model.params[predictor]
            pvalue = model.pvalues[predictor]

            balanced_results.append({
                "Iteration": i + 1,
                "Beta": beta,
                "Odds_ratio": np.exp(beta),
                "P_value": pvalue
            })

        except Exception:
            continue

    coef_df = pd.DataFrame(balanced_results, columns=["Iteration", "Beta", "Odds_ratio", "P_value"])

    # ------------------------------------------
    # Summary
    # ------------------------------------------

    median_beta = coef_df["Beta"].median()

    beta_low = coef_df["Beta"].quantile(
        0.025
    )

    beta_high = coef_df["Beta"].quantile(
        0.975
    )

    # Same direction as full model
    same_direction = (
        np.sign(coef_df["Beta"])
        == np.sign(full_beta)
    ).mean() * 100

    significant_pct = (
        coef_df["P_value"] < 0.05
    ).mean() * 100

    summary = {

        "N_full":
            len(data),

        "N_group_0":
            n0,

        "N_group_1":
            n1,

        "N_balanced_total":
            n_balanced * 2,

        "Full_beta":
            full_beta,

        "Full_OR":
            full_or,

        "Full_P":
            full_p,

        "Balanced_median_beta":
            median_beta,

        "Balanced_beta_95%_low":
            beta_low,

        "Balanced_beta_95%_high":
            beta_high,

        "Same_direction_%":
            same_direction,

        "P_less_0.05_%":
            significant_pct,

        "Successful_iterations":
            len(coef_df)
    }

    return summary, coef_df

# %% Run class-imbalance sensitivity
all_gene_balance_results = []
all_gene_balance_iterations = []
for gene_check in list_genes_con:
    df = df_reg[["response_char", gene_check]].rename(
        columns={gene_check: "gene_value"}).dropna().reset_index(drop=True)
    summary, coef_df = balanced_logistic_sensitivity(
        df=df, predictor="gene_value", covariates=[], n_iter=N_ITER, random_state=42)
    summary["Gene"] = gene_check
    all_gene_balance_results.append(summary)
    coef_df["Gene"] = gene_check
    coef_df["Full_beta"] = summary["Full_beta"]
    all_gene_balance_iterations.append(coef_df)

gene_balance_df = pd.DataFrame(all_gene_balance_results).round({
    "Full_beta": 3, "Full_OR": 3, "Full_P": 4, "Balanced_median_beta": 3,
    "Balanced_beta_95%_low": 3, "Balanced_beta_95%_high": 3,
    "Same_direction_%": 1, "P_less_0.05_%": 1})
gene_balance_iterations_df = pd.concat(all_gene_balance_iterations, ignore_index=True)
gene_balance_df.to_csv(OUTPUT_DIR / "gene_class_balance_summary.csv", index=False)
gene_balance_iterations_df.to_csv(OUTPUT_DIR / "gene_class_balance_iterations.csv", index=False)
with pd.ExcelWriter(OUTPUT_DIR / "gene_class_balance_sensitivity.xlsx") as writer:
    gene_balance_df.to_excel(writer, sheet_name="Summary", index=False)
    gene_balance_iterations_df.to_excel(writer, sheet_name="All_iterations", index=False)

# %% [markdown]
# ## Plot coefficient stability
# The box plots show the distribution of coefficients across successful balanced resampling iterations. Diamonds show the original full-cohort coefficient.

# %% Plot and save
gene_order = list_genes_con
data_to_plot = []
full_betas = []
for gene in gene_order:
    temp = gene_balance_iterations_df[gene_balance_iterations_df["Gene"] == gene]
    data_to_plot.append(temp["Beta"].dropna().values)
    full_betas.append(next(row["Full_beta"] for row in all_gene_balance_results if row["Gene"] == gene))

fig, ax = plt.subplots(figsize=(10, 8))
positions = np.arange(1, len(gene_order) + 1)
ax.boxplot(data_to_plot, vert=False, positions=positions, showfliers=False, widths=0.6)
ax.scatter(full_betas, positions, marker="D", s=45, label="Full-cohort coefficient", zorder=3)
ax.axvline(0, linestyle="--", linewidth=1)
ax.set_yticks(positions)
ax.set_yticklabels(gene_order, fontsize=15)
ax.set_xlabel("Estimated gene coefficient", fontsize=20)
ax.set_ylabel("Gene", fontsize=20)
ax.set_title("Stability of gene coefficients under balanced subsampling", fontsize=20, pad=15)
ax.tick_params(axis="x", which="major", labelsize=14, width=2)
ax.tick_params(axis="y", which="major", labelsize=15, width=2)
ax.legend(fontsize=17, loc="best")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "gene_sensitivity_under_balanced_sampling.jpg", dpi=300, bbox_inches="tight")
plt.show()
