# %% [markdown]
# # Step 4 — Final gene selection and ROC validation
# Use the optimal gene count selected from Step 3. Exhaustively evaluate combinations of exactly that length on the full development dataset, select by accuracy then AUC, fit the final model on the development cohort and evaluate it on the held-out validation cohort.

# %% Imports
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, roc_curve, auc

# %% [markdown]
# ## Input datasets
# results/development.csv and results/validation.csv: participant-level datasets from Step 1 with SUBJID, response_char (0/1), and numeric gene columns. results/exhaustive_candidate_genes.csv: candidate genes from Step 3. Use the Step 3 plot/summary to set the optimal gene count; do not consult the held-out validation results for this choice.

# %% Read inputs and set parameters
OUTPUT_DIR = Path("results")
OPTIMAL_N = 12  # Example: the 12-gene change signature in the source notebook. Review Step 3.
CLASS_WEIGHT = None  # Unweighted logistic regression as in Step 3; use "balanced" if required.
train_test_set = pd.read_csv(OUTPUT_DIR / "development.csv", dtype={"SUBJID": str})
validation_data_set = pd.read_csv(OUTPUT_DIR / "validation.csv", dtype={"SUBJID": str})
selected_features = pd.read_csv(OUTPUT_DIR / "exhaustive_candidate_genes.csv")["ID"].tolist()
if not 1 <= OPTIMAL_N <= len(selected_features):
    raise ValueError("OPTIMAL_N must be between 1 and the number of candidates.")

data_high_select = train_test_set[["response_char"] + selected_features].dropna()
if data_high_select["response_char"].nunique() != 2 or data_high_select["response_char"].value_counts().min() < 10:
    raise ValueError("10-fold CV requires at least 10 complete participants in each class.")

# %% [markdown]
# ## Exhaustive search at the selected length
# The original notebook called a missing full-data search function. This version uses the available full-data accuracy/AUC/MSE function and evaluates every combination of exactly OPTIMAL_N genes. Rank first by accuracy, then AUC (both rounded to 3 decimals, descending, as in the original sort). Use the full development data only. These scores are in-sample, not unbiased performance estimates.

# %% Full-data performance function
def return_accuracy_auc_error_full_data(data_main, selected_features, class_weight=None):
    # Import necessary libraries

    # Create a copy of the dataset
    data = data_main.copy()

    # Encode response variable
    data['response_char'] = data['response_char'].replace('non-responder', 0)
    data['response_char'] = data['response_char'].replace('superresponder', 1)

    # Drop rows with missing values
    data.dropna(inplace=True)

    # Feature matrix and target variable
    X = data[selected_features]
    y = data['response_char']

    # Initialize the logistic regression model
    model = LogisticRegression(random_state=42, max_iter=1000,  class_weight=class_weight)

    # Fit the model on the entire dataset
    model.fit(X, y)

    # Predict on the same dataset
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    auc_score = roc_auc_score(y, y_pred_proba)

    return accuracy, auc_score, mse

# %% Select final genes
result_features = []
for pair in combinations(selected_features, OPTIMAL_N):
    accuracy, auc_score, mse = return_accuracy_auc_error_full_data(
        data_high_select, list(pair), CLASS_WEIGHT)
    result_features.append((list(pair), accuracy, auc_score, mse))

sorted_by_b_and_c = sorted(result_features,
    key=lambda x: (round(x[1], 3), round(x[2], 3)), reverse=True)
pd.DataFrame(sorted_by_b_and_c, columns=["flist", "accuracy", "auc", "mse"]).to_csv(
    OUTPUT_DIR / "final_length_combinations.csv", index=False)
selected_genes = sorted_by_b_and_c[0][0]
pd.DataFrame({"ID": selected_genes}).to_csv(OUTPUT_DIR / "final_selected_genes.csv", index=False)
print("Selected genes:", selected_genes)

# %% [markdown]
# ## ROC curves and validation
# Show the 10 development CV folds and the full-development ROC (in-sample). Fit one final model on the full development data used for selection and predict the untouched validation data using that model. The validation data are never used for ranking. The development CV curves are descriptive because gene selection is not nested inside CV.

# %% Cross-validation ROC function
def roc_all_curves_10_fold_cross_validation(tt_df, selected_features, class_weight=None):
    """
    Perform 10-fold cross-validation and calculate the ROC curve for each fold.

    Parameters:
        tt_df (pd.DataFrame): The dataset containing features and response variable.
        selected_features (list): List of selected features for the model.

    Returns:
        tuple: False positive rates (fprs), true positive rates (tprs), AUCs for each fold, and the mean AUC.
    """

    # Data Preparation
    data = tt_df.copy()
    data['response_char'] = data['response_char'].replace('non-responder', 0)
    data['response_char'] = data['response_char'].replace('superresponder', 1)

    # Feature matrix and target variable with selected features
    X = data[selected_features]
    y = data['response_char']

    # Initialize the logistic regression model
    model = LogisticRegression(random_state=42, max_iter=1000, class_weight=class_weight)

    # Initialize StratifiedKFold with 10 splits
    stratified_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # Lists to store ROC curve information for each fold
    fprs, tprs, aucs = [], [], []

    # Perform 10-fold cross-validation manually to collect ROC data per fold
    for train_index, test_index in stratified_kfold.split(X, y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        # Train the model on the training fold
        model.fit(X_train, y_train)

        # Get the predicted probabilities for the positive class
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Calculate ROC curve and AUC for this fold
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        # Store the results for each fold
        fprs.append(fpr)
        tprs.append(tpr)
        aucs.append(roc_auc)

    # Calculate the mean ROC AUC
    mean_auc = np.mean(aucs)

    return fprs, tprs, aucs, mean_auc

# %% Fit final model and evaluate ROC
fprs, tprs, aucs, mean_auc = roc_all_curves_10_fold_cross_validation(
    data_high_select, selected_genes, CLASS_WEIGHT)
data_val = validation_data_set[["response_char"] + selected_genes].dropna()
if data_val["response_char"].nunique() != 2:
    raise ValueError("Both response classes are required for validation ROC.")
X_train, y_train = data_high_select[selected_genes], data_high_select["response_char"]
X_val, y_val = data_val[selected_genes], data_val["response_char"]

model = LogisticRegression(random_state=42, max_iter=1000, class_weight=CLASS_WEIGHT)
model.fit(X_train, y_train)

y_pred_development = model.predict_proba(X_train)[:, 1]
y_pred_validation = model.predict_proba(X_val)[:, 1]
fpr1, tpr1, _ = roc_curve(y_train, y_pred_development)
fpr2, tpr2, _ = roc_curve(y_val, y_pred_validation)
roc_auc1, roc_auc2 = auc(fpr1, tpr1), auc(fpr2, tpr2)
a1 = accuracy_score(y_train, model.predict(X_train))
a2 = accuracy_score(y_val, model.predict(X_val))

pd.DataFrame({"dataset": ["development", "validation"],
              "N": [len(y_train), len(y_val)],
              "accuracy": [a1, a2], "auc": [roc_auc1, roc_auc2]}).to_csv(
    OUTPUT_DIR / "final_model_metrics.csv", index=False)

# %% Plot ROC curves
colors = ["#1B1623", "#DC6431"]
plt.figure(figsize=(6, 6))
for i in range(10):
    if i == 0:
        plt.plot(fprs[i], tprs[i], color=colors[0],
                 label="Ten-fold cross-validation (development dataset)", alpha=0.2, lw=2)
    else:
        plt.plot(fprs[i], tprs[i], color=colors[0], alpha=0.1, lw=2)

plt.plot(fpr1, tpr1, color=colors[0], lw=2,
         label=f"Development dataset (AUC = {roc_auc1:.2f}, Accuracy = {a1:.2f})")
plt.plot(fpr2, tpr2, color=colors[1], lw=2,
         label=f"Held-out validation dataset (AUC = {roc_auc2:.2f}, Accuracy = {a2:.2f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
plt.xlabel("False Positive Rate", fontsize=20)
plt.ylabel("True Positive Rate", fontsize=20)
plt.legend(loc="lower right", fontsize=10)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tick_params(axis="both", which="major", labelsize=12, width=2)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "final_gene_roc.jpg", dpi=300)
plt.show()
