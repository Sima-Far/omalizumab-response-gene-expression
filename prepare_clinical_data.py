# %% [markdown]
# # Optional — Prepare clinical covariates from SoMOSA clinical files
# Run this only if using the original raw SAS files. Steps 5 and 6 instead accept a prepared participant-level clinical_covariates.csv. The original dose rules are preserved; unused P1 dose, visit 7, ethnicity and all pathway code are removed.

# %% Imports
from pathlib import Path
import re
import numpy as np
import pandas as pd
from analysis_inputs import participant_id

# %% [markdown]
# ## Input datasets
# Five original SoMOSA SAS files: RAW_OCSDOS_anon (SUBJID, FolderName, OCSRES1, OCSRES2, OCSDOCU, OCSDOPL); PAPER_OCS_FORMS_TRACKING (SUBJID, BL_DOSE, Adrenal_suppresion); RAW_ENR_ANON (SUBJID, ENRAGE); RAW_DM_ANON (SUBJID, SEX); RAW_SMKHIST_ANON (SUBJID, SUHIST). See README for example structures.

# %% Input paths
DATA_DIR = Path("data")
OUTPUT_FILE = DATA_DIR / "clinical_covariates.csv"

df_o_dose_2 = pd.read_sas(DATA_DIR / "RAW_OCSDOS_anon.sas7bdat", encoding="utf-8")
df_o_dose_1 = pd.read_sas(DATA_DIR / "PAPER_OCS_FORMS_TRACKING.sas7bdat", encoding="utf-8")
df_age = pd.read_sas(DATA_DIR / "RAW_ENR_ANON.sas7bdat", encoding="utf-8")
df_sex = pd.read_sas(DATA_DIR / "RAW_DM_ANON.sas7bdat", encoding="utf-8")
df_smoking = pd.read_sas(DATA_DIR / "RAW_SMKHIST_ANON.sas7bdat", encoding="utf-8")

for df in [df_o_dose_2, df_o_dose_1, df_age, df_sex, df_smoking]:
    df["SUBJID"] = df["SUBJID"].map(participant_id)

# %% [markdown]
# ## Prepare OCS dose
# As in the original: prioritise Visit 17, otherwise Visit 16 (4wk); use 0 if no such visit or OCSRES2 is 1. Baseline adrenal suppression marked YES is coded 0; missing baseline values and X are treated as zero. These study-specific conventions require confirmation before reuse. OCS_change = OCS_visit17 − BL_DOSE.

# %% Original dose functions
def build_subjid_dict(df):
    subjid_dict = {}

    for subjid, group in df.groupby("SUBJID"):
        value = 0.0  # default

        # Check Visit 17 first
        visit17 = group[group["FolderName"] == "Visit 17"]
        visit16 = group[group["FolderName"] == "Visit 16 (4wk)"]

        if not visit17.empty:
            row = visit17.iloc[0]  # take the first row if multiple
            if row["OCSRES2"] == 1.0:
                value = 0.0
            elif row["OCSRES1"] == 1.0:
                value = row["OCSDOCU"]
            else:
                value =row["OCSDOCU"]

        elif not visit16.empty:
            row = visit16.iloc[0]
            if row["OCSRES2"] == 1.0:
                value = 0.0
            elif row["OCSRES1"] == 1.0:
                value = row["OCSDOPL"]
            else:
                value = row["OCSDOPL"]
        else:
            value = 0.0  # no Visit 17 or 16

        subjid_dict[subjid] = value

    return subjid_dict


def clean_bl_value(val):
    """Convert strings like '25mg' to float, keep 'X' as 'X', keep numbers as float."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        v = val.strip()
        if v.upper() == "X":   # keep as "X"
            return "X"
        # regex for numbers with optional 'mg'
        match = re.match(r'^([0-9]*\.?[0-9]+)\s*mg$', v.lower())
        if match:
            return float(match.group(1))
        # try plain number string
        try:
            return float(v)
        except ValueError:
            return v   # return the raw string if nothing matches
    return val


def build_bl_dose_dict(df_main,
                       subj_col='SUBJID',
                       bl_col='BL_DOSE',
                       adrenal_col='Adrenal_suppresion'):
    bl_dict = {}
    d = df_main[[subj_col, bl_col, adrenal_col]].copy()
    d['adrenal_yes'] = d[adrenal_col].astype(str).str.upper().fillna('') == 'YES'

    for subj, group in d.groupby(subj_col):
        if group['adrenal_yes'].any():
            bl_dict[subj] = 0.0
            continue
        bl_vals = group[bl_col].dropna().tolist()
        if len(bl_vals) == 0:
            bl_val = None
        else:
            bl_val = clean_bl_value(bl_vals[0])
        bl_dict[subj] = bl_val
    return bl_dict


def construct_subject_df_from_ocs(ocs_dict, bl_dict,
                                  subj_col='SUBJID', oc_col='OCS_visit17', bl_col='BL_DOSE'):
    """
    Build dataframe from ocs_dict, map BL_DOSE from bl_dict (missing -> NaN).
    """
    df = pd.DataFrame({
        subj_col: list(ocs_dict.keys()),
        oc_col: list(ocs_dict.values())
    })
    # Map BL_DOSE
    df[bl_col] = df[subj_col].map(bl_dict)
    return df

# %% Prepare and merge clinical covariates
ocs_dict = build_subjid_dict(df_o_dose_2)
bl_dict = build_bl_dose_dict(df_o_dose_1)
df_ocs = construct_subject_df_from_ocs(ocs_dict, bl_dict)
df_ocs["BL_DOSE"] = df_ocs["BL_DOSE"].replace("X", np.nan).fillna(0.0)
df_ocs["BL_DOSE"] = pd.to_numeric(df_ocs["BL_DOSE"], errors="raise")
df_ocs["OCS_visit17"] = pd.to_numeric(df_ocs["OCS_visit17"], errors="raise")
df_ocs["OCS_change"] = df_ocs["OCS_visit17"] - df_ocs["BL_DOSE"]
df_ocs["in_ocs_records"] = 1

df_sex["SEX"] = df_sex["SEX"].replace({"Female": 1, "Male": 0})
df_smoking["SUHIST"] = df_smoking["SUHIST"].replace({"Yes": 1, "No": 0})
age_dict = dict(zip(df_age["SUBJID"], df_age["ENRAGE"]))
sex_dict = dict(zip(df_sex["SUBJID"], df_sex["SEX"]))
smoking_dict = dict(zip(df_smoking["SUBJID"], df_smoking["SUHIST"]))

# Keep demographics for all available participants, and identify the OCS cohort.
subject_ids = sorted(set(ocs_dict) | set(age_dict) | set(sex_dict) | set(smoking_dict))
df_subj = pd.DataFrame({"SUBJID": subject_ids}).merge(df_ocs, on="SUBJID", how="left")
df_subj["in_ocs_records"] = df_subj["in_ocs_records"].fillna(0).astype(int)
df_subj["age"] = df_subj["SUBJID"].map(age_dict)
df_subj["Sex"] = df_subj["SUBJID"].map(sex_dict)
df_subj["smoking"] = df_subj["SUBJID"].map(smoking_dict)
df_subj.to_csv(OUTPUT_FILE, index=False)
