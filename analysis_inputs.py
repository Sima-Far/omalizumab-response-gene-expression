# %% [markdown]
# # Shared input preparation
# Used by Steps 1 and 5–7. Only reads and aligns the user-provided datasets.

# %% Imports
import pandas as pd

# %% [markdown]
# ## Input datasets
# Gene matrix: first column ID (or gene); remaining columns are participant IDs. Response table: SUBJID and response_char. CoV prefixes are optional.

# %% Load and align datasets
def participant_id(value):
    value = str(value).strip()
    if value.startswith("CoV"):
        value = value[3:]
    # SAS participant identifiers are often stored as floats (e.g. 101.0).
    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]
    return value


def read_response(response_file):
    df = pd.read_csv(response_file, dtype={"SUBJID": str})
    df["SUBJID"] = df["SUBJID"].map(participant_id)
    df["response_char"] = df["response_char"].replace({
        "responder": 1, "superresponder": 1,
        "non-responder": 0
    })
    df = df[df["response_char"].isin([0, 1])].copy()
    df["response_char"] = df["response_char"].astype(int)
    if df["SUBJID"].duplicated().any():
        raise ValueError("Response table must contain one row per participant.")
    return df[["SUBJID", "response_char"]]


def read_gene_matrix(gene_file, gene_column="ID"):
    df = pd.read_csv(gene_file, dtype={gene_column: str}).rename(columns={gene_column: "ID"})
    if df["ID"].duplicated().any():
        raise ValueError("Gene matrix must contain one row per gene.")
    if df["ID"].isna().any():
        raise ValueError("Gene names cannot be missing.")
    df = df.set_index("ID").apply(pd.to_numeric, errors="coerce")
    df.columns = df.columns.map(participant_id)
    if df.columns.duplicated().any():
        raise ValueError("Participant columns must be unique.")
    return df


def read_subject_data(gene_file, response_file, gene_column="ID"):
    df_gene = read_gene_matrix(gene_file, gene_column)
    df_response = read_response(response_file)
    df_reg = df_gene.T.rename_axis("SUBJID").reset_index()
    df_reg = df_reg.merge(df_response, on="SUBJID", how="inner")
    df_reg = df_reg[["SUBJID", "response_char"] + df_gene.index.tolist()]
    if df_reg.empty:
        raise ValueError("No matching participant IDs in gene and response datasets.")
    return df_reg
