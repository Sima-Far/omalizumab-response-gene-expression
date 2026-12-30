# %% [markdown]
# # Step 3 — Exhaustive feature selection with cross-validation
# Evaluate every non-empty combination of the first 20 ranked genes on the development dataset using stratified 10-fold cross-validation. Save all combination scores by subset length, then plot the train/test accuracy, AUC and mean squared error.

# %% Imports
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error

# %% [markdown]
# ## Input datasets
# results/development.csv: participant rows with SUBJID, response_char (0/1), and gene columns. results/top_20_genes.csv: the ordered list of genes, ID, mean_importance and std_importance from Step 2.

# %% Read inputs and set options
OUTPUT_DIR = Path("results")
EXHAUSTIVE_DIR = OUTPUT_DIR / "exhaustive_cv"
EXHAUSTIVE_DIR.mkdir(parents=True, exist_ok=True)
RUN_SEARCH = True  # Set False to plot existing complete result CSVs.
train_test_set = pd.read_csv(OUTPUT_DIR / "development.csv", dtype={"SUBJID": str})
sorted_genes = pd.read_csv(OUTPUT_DIR / "top_20_genes.csv")["ID"].head(20).tolist()
data_high_select = train_test_set[["response_char"] + sorted_genes]
train_test_set[["SUBJID", "response_char"] + sorted_genes].to_csv(
    OUTPUT_DIR / "development_top_20_genes.csv", index=False)
if not sorted_genes or data_high_select.dropna()["response_char"].value_counts().min() < 10:
    raise ValueError("10-fold CV requires at least 10 complete participants in each class.")
pd.DataFrame({"ID": sorted_genes}).to_csv(OUTPUT_DIR / "exhaustive_candidate_genes.csv", index=False)

# %% [markdown]
# ## Important: computational time
# 20 genes yield 1,048,575 non-empty combinations and 10,485,750 logistic-regression fits for 10-fold CV. Running the complete search may take many hours or days. Results are written to separate CSVs for each feature count; keep them for plotting and reproducibility. Use RUN_SEARCH=False only with CSVs from the same inputs. The original complete-case handling across the full candidate set is retained.

# %% Original cross-validation function
def return_accuracy_auc_error_cv(data_main, selected_features, n_splits=10):
    """
    Evaluate model performance using 10-fold cross-validation.

    Parameters:
        data_main (DataFrame): The dataset.
        selected_features (list): The feature combination to evaluate.
        n_splits (int): Number of folds for cross-validation.

    Returns:
        dict: Performance metrics (mean and std) for train and test sets.
    """
    # Initialize lists to store metrics
    train_acc, test_acc = [], []
    train_auc, test_auc = [], []
    train_mse, test_mse = [], []

    # Preprocess dataset
    data = data_main.copy()
    data['response_char'] = data['response_char'].replace('non-responder', 0)
    data['response_char'] = data['response_char'].replace('superresponder', 1)
    data.dropna(inplace=True)

    # Feature matrix and target variable
    X = data[selected_features]
    y = data['response_char']

    # Stratified K-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        # Initialize and fit the model
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        # Predict and calculate metrics for train data
        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        train_acc.append(accuracy_score(y_train, y_train_pred))
        train_auc.append(roc_auc_score(y_train, y_train_proba))
        train_mse.append(mean_squared_error(y_train, y_train_pred))

        # Predict and calculate metrics for test data
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]
        test_acc.append(accuracy_score(y_test, y_test_pred))
        test_auc.append(roc_auc_score(y_test, y_test_proba))
        test_mse.append(mean_squared_error(y_test, y_test_pred))

    # Calculate mean and std for each metric
    results = {
        "train_accuracy_mean": np.mean(train_acc),
        "train_accuracy_std": np.std(train_acc),
        "test_accuracy_mean": np.mean(test_acc),
        "test_accuracy_std": np.std(test_acc),
        "train_auc_mean": np.mean(train_auc),
        "train_auc_std": np.std(train_auc),
        "test_auc_mean": np.mean(test_auc),
        "test_auc_std": np.std(test_auc),
        "train_mse_mean": np.mean(train_mse),
        "train_mse_std": np.std(train_mse),
        "test_mse_mean": np.mean(test_mse),
        "test_mse_std": np.std(test_mse),
    }

    return results

# %% Evaluate combinations by feature count
if RUN_SEARCH:
    for length in range(1, len(sorted_genes) + 1):
        print(f"Evaluating {length}-gene combinations", flush=True)
        combination_scores = []
        for pair in combinations(sorted_genes, length):
            result = return_accuracy_auc_error_cv(data_high_select, list(pair), n_splits=10)
            combination_scores.append({"flist": list(pair), **result})
        pd.DataFrame(combination_scores).to_csv(
            EXHAUSTIVE_DIR / f"exhaustive_cv_{length:02d}.csv", index=False)

# %% [markdown]
# ## Summarise and plot
# The plotted mean is the average CV mean across combinations at that feature count. Error bars are the standard deviation across combination means (not the average within-fold SD). Review the curves to choose the optimal subset size for Step 4.

# %% Aggregate saved outputs
mean_std_by_length = {}
for length in range(1, len(sorted_genes) + 1):
    df_ex_result = pd.read_csv(EXHAUSTIVE_DIR / f"exhaustive_cv_{length:02d}.csv")
    mean_std_by_length[length] = {}
    for metric in ["accuracy", "mse", "auc"]:
        for split in ["train", "test"]:
            values = df_ex_result[f"{split}_{metric}_mean"]
            mean_std_by_length[length][f"{split}_{metric}_mean"] = values.mean()
            mean_std_by_length[length][f"{split}_{metric}_std"] = values.std() if len(values) > 1 else 0.0

pd.DataFrame.from_dict(mean_std_by_length, orient="index").rename_axis(
    "number_of_genes").to_csv(OUTPUT_DIR / "exhaustive_summary_by_length.csv")

# %% Plotting function
def plot_train_test_acc_err_auc_n_feature(mean_std_by_length):

    # 5. Plot the Results
    lengths = list(mean_std_by_length.keys())

    train_means = [mean_std_by_length[length]['train_accuracy_mean'] for length in lengths]
    train_stds = [mean_std_by_length[length]['train_accuracy_std'] for length in lengths]
    test_means = [mean_std_by_length[length]['test_accuracy_mean'] for length in lengths]
    test_stds = [mean_std_by_length[length]['test_accuracy_std'] for length in lengths]

    train_mse_means = [mean_std_by_length[length]['train_mse_mean'] for length in lengths]
    train_mse_stds = [mean_std_by_length[length]['train_mse_std'] for length in lengths]
    test_mse_means = [mean_std_by_length[length]['test_mse_mean'] for length in lengths]
    test_mse_stds = [mean_std_by_length[length]['test_mse_std'] for length in lengths]

    # Collect AUC data if available
    train_auc_means = [mean_std_by_length[length]['train_auc_mean'] for length in lengths if mean_std_by_length[length]['train_auc_mean'] is not None]
    train_auc_stds = [mean_std_by_length[length]['train_auc_std'] for length in lengths if mean_std_by_length[length]['train_auc_std'] is not None]
    test_auc_means = [mean_std_by_length[length]['test_auc_mean'] for length in lengths if mean_std_by_length[length]['test_auc_mean'] is not None]
    test_auc_stds = [mean_std_by_length[length]['test_auc_std'] for length in lengths if mean_std_by_length[length]['test_auc_std'] is not None]

    plt.figure(figsize=(12, 12))

    # Plot accuracy
    plt.subplot(3, 1, 1)
    plt.errorbar(lengths, train_means, yerr=train_stds, fmt='-o', label='Train Accuracy', color='blue')
    plt.errorbar(lengths, test_means, yerr=test_stds, fmt='-o', label='Test Accuracy', color='red')
    plt.xlabel('Number of Features')
    plt.ylabel('Accuracy')
    plt.title('Train and Test Accuracy vs. Number of Features')
    plt.legend()
    plt.xticks(lengths)
    plt.grid(True)

    # Plot mean squared error
    plt.subplot(3, 1, 2)
    plt.errorbar(lengths, train_mse_means, yerr=train_mse_stds, fmt='-o', label='Train MSE', color='blue')
    plt.errorbar(lengths, test_mse_means, yerr=test_mse_stds, fmt='-o', label='Test MSE', color='red')
    plt.xlabel('Number of Features')
    plt.ylabel('Mean Squared Error')
    plt.title('Train and Test Mean Squared Error vs. Number of Features')
    plt.legend()
    plt.xticks(lengths)
    plt.grid(True)

    # Plot AUC if available
    #if train_auc_means and test_auc_means:
    plt.subplot(3, 1, 3)
    plt.errorbar(lengths, train_auc_means, yerr=train_auc_stds, fmt='-o', label='Train AUC', color='blue')
    plt.errorbar(lengths, test_auc_means, yerr=test_auc_stds, fmt='-o', label='Test AUC', color='red')
    plt.xlabel('Number of Features')
    plt.ylabel('AUC')
    plt.title('Train and Test AUC vs. Number of Features')
    plt.legend()
    plt.xticks(lengths)
    plt.grid(True)

    plt.tight_layout()

# %% Plot and save
plot_train_test_acc_err_auc_n_feature(mean_std_by_length)
plt.savefig(OUTPUT_DIR / "model_performance_by_gene_count.jpg", dpi=300)
plt.show()
