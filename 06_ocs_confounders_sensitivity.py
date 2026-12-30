# %% [markdown]
# # Step 6 — Gene confounding: baseline OCS and OCS change
# Use ordinary least-squares regression to compare the response effect on gene values before and after OCS adjustment. Repeat the unadjusted model after excluding participants with baseline OCS dose above zero.

# %% Imports
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from analysis_inputs import read_subject_data, participant_id

# %% [markdown]
# ## Input datasets
# TopMD heights or precomputed log2 fold changes: ID (or gene) plus participant columns. Response CSV: SUBJID, response_char. Change and baseline use separate gene matrices and lists; change PERIOD to switch. Clinical covariate CSV: SUBJID, BL_DOSE (baseline OCS), OCS_visit17 (week-52 or fallback dose), OCS_change (OCS_visit17 minus BL_DOSE), in_ocs_records. Run the optional preparation script with the original SAS records or provide the prepared CSV. Dose variables must be in the same units.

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

list_genes = list_genes_con + (["SLC2A4"] if PERIOD == "change" else [])

CLINICAL_FILE = Path("data/clinical_covariates.csv")
df_reg = read_subject_data(GENE_FILE, RESPONSE_FILE, GENE_COLUMN)
df_clinical = pd.read_csv(CLINICAL_FILE, dtype={"SUBJID": str})
df_clinical["SUBJID"] = df_clinical["SUBJID"].map(participant_id)
df_reg = df_reg.merge(df_clinical, on="SUBJID", how="inner", validate="one_to_one")

df_reg = df_reg[df_reg["in_ocs_records"] == 1].copy()

# %% [markdown]
# ## OCS confounding models
# Preserve the original direction: gene_value ~ response_char, gene_value ~ response_char + BL_DOSE, and gene_value ~ response_char + OCS_change. Flag absolute coefficient changes of at least 10.1%. The original models use their available cases; inspect N.

# %% OLS confounding function
def gene_ocs_models(df, gene_check):
    models = {
        "Unadjusted": "gene_value ~ response_char",
        "Baseline OCS dose": "gene_value ~ response_char + BL_DOSE",
        "OCS change": "gene_value ~ response_char + OCS_change"
    }

    fitted_models = {}
    for model_name, formula in models.items():
        fitted_models[model_name] = smf.ols(formula, data=df).fit()

    beta_unadjusted = fitted_models["Unadjusted"].params["response_char"]
    CONF_THRESHOLD = 10.1
    results = []
    for model_name, model in fitted_models.items():
        beta = model.params["response_char"]
        pvalue = model.pvalues["response_char"]
        ci_low, ci_high = model.conf_int().loc["response_char"]
        if model_name == "Unadjusted":
            percent_change = 0
            confounder = "Reference"
        else:
            percent_change = (abs(beta - beta_unadjusted) / abs(beta_unadjusted) * 100
                              if abs(beta_unadjusted) > 1e-10 else np.nan)
            confounder = "Yes" if pd.notna(percent_change) and percent_change >= CONF_THRESHOLD else "No"

        results.append({
            "Gene": gene_check,
            "Model": model_name,
            "Beta_response": beta,
            "Beta_95CI_low": ci_low,
            "Beta_95CI_high": ci_high,
            "Beta (95% CI)": f"{beta:.3f} ({ci_low:.3f}–{ci_high:.3f})",
            "P_value": pvalue,
            "Change_from_unadjusted_%": percent_change,
            "Potential_confounder": confounder,
            "N": int(model.nobs)
        })
    return results

# %% Run OCS confounding models
all_gene_results = []
for gene_check in list_genes:
    df = df_reg[["response_char", gene_check, "BL_DOSE", "OCS_change"]].rename(
        columns={gene_check: "gene_value"}).dropna(subset=["gene_value"])
    all_gene_results.extend(gene_ocs_models(df, gene_check))

gene_results_df = pd.DataFrame(all_gene_results).round({
    "Beta_response": 3, "Beta_95CI_low": 3, "Beta_95CI_high": 3,
    "P_value": 4, "Change_from_unadjusted_%": 1})
gene_results_df.to_excel(OUTPUT_DIR / "gene_ocs_confounder_results.xlsx", index=False)

# %% [markdown]
# ## Baseline OCS sensitivity
# Compare the response coefficient, 95% confidence interval, p-value and N in the full OCS cohort versus the subset with BL_DOSE == 0. The original rules for treating unknown/X baseline dose as zero are applied in the optional preparation script.

# %% Baseline OCS sensitivity function
def baseline_ocs_sensitivity(df, gene_check):
    full_model = smf.ols("gene_value ~ response_char", data=df).fit()
    df_no_baseline_ocs = df[df["BL_DOSE"] == 0].copy()
    restricted_model = smf.ols("gene_value ~ response_char", data=df_no_baseline_ocs).fit()

    results = []
    for analysis_name, model in {
        "Full cohort": full_model,
        "Excluded baseline OCS users": restricted_model
    }.items():
        beta = model.params["response_char"]
        pvalue = model.pvalues["response_char"]
        ci_low, ci_high = model.conf_int().loc["response_char"]
        results.append({
            "Gene": gene_check,
            "Analysis": analysis_name,
            "Beta_response": beta,
            "Beta_95CI_low": ci_low,
            "Beta_95CI_high": ci_high,
            "Beta (95% CI)": f"{beta:.3f} ({ci_low:.3f}–{ci_high:.3f})",
            "P_value": pvalue,
            "N": int(model.nobs)
        })
    return results

# %% Run sensitivity analysis
all_gene_sensitivity_results = []
for gene_check in list_genes:
    df = df_reg[["response_char", gene_check, "BL_DOSE"]].rename(
        columns={gene_check: "gene_value"}).dropna(subset=["gene_value"])
    all_gene_sensitivity_results.extend(baseline_ocs_sensitivity(df, gene_check))

gene_sensitivity_df = pd.DataFrame(all_gene_sensitivity_results).round({
    "Beta_response": 3, "Beta_95CI_low": 3, "Beta_95CI_high": 3, "P_value": 4})
gene_sensitivity_df.to_excel(OUTPUT_DIR / "gene_baseline_ocs_sensitivity.xlsx", index=False)
