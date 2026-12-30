# %% [markdown]
# # Step 5 — Gene confounding: age, sex and smoking
# Fit unadjusted and adjusted logistic regression models for response, compare the gene coefficients, and bootstrap the joint demographic adjustment using 2,000 replicates. Retains both the baseline and change analyses without duplicate code.

# %% Imports
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from analysis_inputs import read_subject_data, participant_id

# %% [markdown]
# ## Input datasets
# TopMD heights or precomputed log2 fold changes: ID (or gene) plus participant columns. Response CSV: SUBJID, response_char. Change and baseline use separate gene matrices and lists; change PERIOD to switch. Clinical covariate CSV: SUBJID, age (years), Sex (0=male, 1=female), smoking (0=no, 1=yes), in_ocs_records (1=participant in raw OCS records, 0=otherwise). The flag reproduces the original standard-analysis cohort. To analyse all participants set the flag to 1 for everyone. See optional prepare_clinical_data.py.

# %% Input paths, genes and parameters
PERIOD = "change"  # Change to "baseline" to run the baseline gene analysis.
GENE_COLUMN = "ID"
GENE_FILE = Path(f"data/TopMD_heights_{PERIOD}.csv")
RESPONSE_FILE = Path("data/response.csv")
OUTPUT_DIR = Path("results") / PERIOD
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

change_genes = ['TNNT3', 'BORCS8-MEF2B', 'ZNF804A', 'PHF7', 'CDKN2C', 'FIS1', 'TRA2A', 'OSBPL5', 'TMEM163', 'LILRA2', 'ZBTB11', 'ABCC4']
baseline_genes = ['LRMDA', 'KBTBD4', 'MYCBPAP', 'JAKMIP3', 'ABCC4', 'CA4']
list_genes_con = change_genes if PERIOD == "change" else baseline_genes

# The original standard change analysis also examined SLC2A4.
list_genes = list_genes_con + (["SLC2A4"] if PERIOD == "change" else [])
N_BOOT = 2000

CLINICAL_FILE = Path("data/clinical_covariates.csv")
df_reg = read_subject_data(GENE_FILE, RESPONSE_FILE, GENE_COLUMN)
df_clinical = pd.read_csv(CLINICAL_FILE, dtype={"SUBJID": str})
df_clinical["SUBJID"] = df_clinical["SUBJID"].map(participant_id)
df_reg = df_reg.merge(df_clinical, on="SUBJID", how="inner", validate="one_to_one")

# %% [markdown]
# ## Standard logistic models
# Compare response ~ gene with adjustment for age, sex, smoking individually and jointly. Preserve the original 10.1% threshold and OCS-record cohort for this analysis. The models use their own available complete cases, as in the standard analysis in the notebook; N is reported for each model.

# %% Logistic-regression function
def gene_demographic_models(df, gene_check, models, conf_threshold):
    # Original logistic models and coefficient-change calculation.
    fitted_models = {}
    for model_name, formula in models.items():
        fitted_models[model_name] = smf.logit(formula, data=df).fit(disp=False)

    beta_unadjusted = fitted_models["Unadjusted"].params["gene_value"]
    results = []
    for model_name, model in fitted_models.items():
        beta = model.params["gene_value"]
        pvalue = model.pvalues["gene_value"]
        odds_ratio = np.exp(beta)
        OR_low, OR_high = np.exp(model.conf_int().loc["gene_value"])

        if model_name == "Unadjusted":
            percent_change = 0
            confounder = "Reference"
        else:
            percent_change = (abs(beta - beta_unadjusted) / abs(beta_unadjusted) * 100
                              if abs(beta_unadjusted) > 1e-8 else np.nan)
            confounder = "Yes" if percent_change >= conf_threshold else "No"

        results.append({
            "Gene": gene_check,
            "Model": model_name,
            "Beta_gene": beta,
            "Odds_ratio": odds_ratio,
            "OR_95CI_low": OR_low,
            "OR_95CI_high": OR_high,
            "OR (95% CI)": f"{odds_ratio:.3f} ({OR_low:.3f}–{OR_high:.3f})",
            "P_value": pvalue,
            "Change_from_unadjusted_%": percent_change,
            "Potential_confounder": confounder,
            "N": int(model.nobs)
        })
    return results

# %% Run demographic confounding models
models = {
    "Unadjusted": "response_char ~ gene_value",
    "Age": "response_char ~ gene_value + age",
    "Sex": "response_char ~ gene_value + C(Sex)",
    "Smoking": "response_char ~ gene_value + C(smoking)",
    "Age + Sex + Smoking": "response_char ~ gene_value + age + C(Sex) + C(smoking)"
}
all_gene_results = []
for gene_check in list_genes:
    df = df_reg.loc[df_reg["in_ocs_records"] == 1,
                    ["response_char", gene_check, "age", "Sex", "smoking"]].rename(
        columns={gene_check: "gene_value"}).dropna(subset=["gene_value"])
    all_gene_results.extend(gene_demographic_models(df, gene_check, models, 10.1))

gene_results_df = pd.DataFrame(all_gene_results).round({"Beta_gene": 3, "Odds_ratio": 3, "OR_95CI_low": 3, "OR_95CI_high": 3,
            "P_value": 4, "Change_from_unadjusted_%": 1})
gene_results_df.to_excel(OUTPUT_DIR / "gene_demographic_model_results.xlsx", index=False)

# %% [markdown]
# ## Bootstrap joint demographic adjustment
# Use all available gene/response/demographic complete cases, not just the OCS-record cohort (as in the original bootstrap analysis). Use the same participants for the adjusted and unadjusted models. Bootstrap with replacement, seed 42, 2,000 replicates. The complete-case model flag uses 10% as in the bootstrap cell.

# %% Original bootstrap function
def confounding_bootstrap_logit(
    df,
    predictor,
    covariate_formula,
    required_covariate_cols,
    n_boot=2000,
    random_state=42
):
    """
    Compare:
        response_char ~ predictor
    versus:
        response_char ~ predictor + covariate

    predictor is the gene value (gene_value).
    """

    required_cols = [
        "response_char",
        predictor
    ] + required_covariate_cols

    data = (
        df[required_cols]
        .dropna()
        .reset_index(drop=True)
    )

    if data["response_char"].nunique() < 2:
        return None

    formula_unadjusted = (
        f"response_char ~ {predictor}"
    )

    formula_adjusted = (
        f"response_char ~ {predictor} + {covariate_formula}"
    )

    model_unadj = smf.logit(
        formula_unadjusted,
        data=data
    ).fit(disp=False)

    model_adj = smf.logit(
        formula_adjusted,
        data=data
    ).fit(disp=False)

    beta_unadj = model_unadj.params[predictor]
    beta_adj = model_adj.params[predictor]

    beta_difference = beta_adj - beta_unadj

    if abs(beta_unadj) > 1e-8:
        observed_percent_change = (
            abs(beta_adj - beta_unadj)
            / abs(beta_unadj)
        ) * 100
    else:
        observed_percent_change = np.nan

    rng = np.random.default_rng(random_state)

    boot_percent_changes = []
    boot_beta_differences = []

    for i in range(n_boot):

        idx = rng.choice(
            len(data),
            size=len(data),
            replace=True
        )

        boot_df = (
            data.iloc[idx]
            .reset_index(drop=True)
        )

        if boot_df["response_char"].nunique() < 2:
            continue

        try:

            m0 = smf.logit(
                formula_unadjusted,
                data=boot_df
            ).fit(disp=False)

            m1 = smf.logit(
                formula_adjusted,
                data=boot_df
            ).fit(disp=False)

            b0 = m0.params[predictor]
            b1 = m1.params[predictor]

            boot_beta_differences.append(
                b1 - b0
            )

            if abs(b0) > 1e-8:

                pct = (
                    abs(b1 - b0)
                    / abs(b0)
                ) * 100

                if np.isfinite(pct):
                    boot_percent_changes.append(pct)

        except Exception:
            continue

    boot_percent_changes = np.array(
        boot_percent_changes
    )

    boot_beta_differences = np.array(
        boot_beta_differences
    )

    if len(boot_percent_changes) > 0:

        pct_median = np.median(
            boot_percent_changes
        )

        pct_low = np.percentile(
            boot_percent_changes,
            2.5
        )

        pct_high = np.percentile(
            boot_percent_changes,
            97.5
        )

        over_10 = (
            boot_percent_changes >= 10
        ).mean() * 100

        over_15 = (
            boot_percent_changes >= 15
        ).mean() * 100

        over_20 = (
            boot_percent_changes >= 20
        ).mean() * 100

    else:

        pct_median = np.nan
        pct_low = np.nan
        pct_high = np.nan
        over_10 = np.nan
        over_15 = np.nan
        over_20 = np.nan

    if len(boot_beta_differences) > 0:

        beta_diff_low = np.percentile(
            boot_beta_differences,
            2.5
        )

        beta_diff_high = np.percentile(
            boot_beta_differences,
            97.5
        )

    else:

        beta_diff_low = np.nan
        beta_diff_high = np.nan

    return {
        "N": len(data),

        "N_responder":
            int((data["response_char"] == 1).sum()),

        "N_non_responder":
            int((data["response_char"] == 0).sum()),

        "Beta_unadjusted":
            beta_unadj,

        "Beta_adjusted":
            beta_adj,

        "Beta_difference":
            beta_difference,

        "Beta_difference_95CI_low":
            beta_diff_low,

        "Beta_difference_95CI_high":
            beta_diff_high,

        "P_unadjusted":
            model_unadj.pvalues[predictor],

        "P_adjusted":
            model_adj.pvalues[predictor],

        "Observed_change_%":
            observed_percent_change,

        "Bootstrap_median_change_%":
            pct_median,

        "Bootstrap_change_95CI_low":
            pct_low,

        "Bootstrap_change_95CI_high":
            pct_high,

        "Bootstrap_%_over_10":
            over_10,

        "Bootstrap_%_over_15":
            over_15,

        "Bootstrap_%_over_20":
            over_20,

        "Successful_bootstraps":
            len(boot_beta_differences)
    }

# %% Run bootstrap models
all_results = []
all_demographic_bootstrap_results = []
joint_models = {name: models[name] for name in ["Unadjusted", "Age + Sex + Smoking"]}

for gene_check in list_genes_con:
    df = df_reg[["response_char", gene_check, "age", "Sex", "smoking"]].rename(
        columns={gene_check: "gene_value"}).dropna().reset_index(drop=True)
    all_results.extend(gene_demographic_models(df, gene_check, joint_models, 10.0))
    result = confounding_bootstrap_logit(
        df=df, predictor="gene_value",
        covariate_formula="age + C(Sex) + C(smoking)",
        required_covariate_cols=["age", "Sex", "smoking"],
        n_boot=N_BOOT, random_state=42)
    if result is not None:
        result["Gene"] = gene_check
        result["Covariate"] = "Age + Sex + Smoking"
        all_demographic_bootstrap_results.append(result)

gene_results_df = pd.DataFrame(all_results).round({"Beta_gene": 3, "Odds_ratio": 3, "OR_95CI_low": 3, "OR_95CI_high": 3,
            "P_value": 4, "Change_from_unadjusted_%": 1})
gene_results_df.to_excel(OUTPUT_DIR / "gene_demographic_complete_case_models.xlsx", index=False)
gene_demographic_bootstrap_df = pd.DataFrame(all_demographic_bootstrap_results).round({"Beta_unadjusted": 3, "Beta_adjusted": 3, "Beta_difference": 3,
    "Beta_difference_95CI_low": 3, "Beta_difference_95CI_high": 3,
    "P_unadjusted": 4, "P_adjusted": 4, "Observed_change_%": 1,
    "Bootstrap_median_change_%": 1, "Bootstrap_change_95CI_low": 1,
    "Bootstrap_change_95CI_high": 1, "Bootstrap_%_over_10": 1,
    "Bootstrap_%_over_15": 1, "Bootstrap_%_over_20": 1})
gene_demographic_bootstrap_df.to_excel(OUTPUT_DIR / "gene_demographic_bootstrap.xlsx", index=False)
