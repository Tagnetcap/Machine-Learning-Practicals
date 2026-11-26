# Machine Learning Practicals (From Scratch in Python)

An independent, educational repository of core **Machine Learning Lab Practicals** implemented **from mathematical first principles** in Python, without using pre-built ML estimators (`scikit-learn`, `tensorflow`, `pytorch`, etc.).

Every script is **standalone**, **interactive** (accepting custom datasets, feature names, algorithm parameters, and prediction queries from the user), and prints **step-by-step intermediate calculations** alongside final results.

---

## Repository Structure

```text
Machine-Learning-Practicals/
├── README.md
├── requirements.txt
├── .gitignore
├── regression/
│   ├── linear_regression.py
│   ├── multiple_linear_regression.py
│   └── polynomial_regression.py
├── classification/
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── naive_bayes.py
│   ├── knn_classification.py
│   └── logistic_regression.py
├── neural_networks/
│   └── ann_backpropagation.py
├── clustering/
│   ├── kmeans.py
│   ├── kmedoids.py
│   ├── single_link.py
│   ├── complete_link.py
│   ├── average_link.py
│   └── dbscan.py
└── dimensionality_reduction/
    └── pca.py
```

---

## Implemented Practicals

| # | Category | File | Algorithm & From-Scratch Approach |
|---|----------|------|-----------------------------------|
| 1 | Regression | `regression/linear_regression.py` | Simple Linear Regression using closed-form Ordinary Least Squares (OLS), deviation table, MSE, RMSE, and $R^2$. |
| 2 | Regression | `regression/multiple_linear_regression.py` | Multiple Linear Regression using Z-score feature standardization and Batch Gradient Descent, converting weights back to original scale. |
| 3 | Regression | `regression/polynomial_regression.py` | Polynomial Regression of degree $p$ using a Vandermonde matrix and Gauss-Jordan elimination with partial pivoting on the Normal Equation. |
| 4 | Classification | `classification/decision_tree.py` | ID3 Decision Tree using Shannon Entropy and Information Gain (supports both categorical and numerical features). |
| 5 | Classification | `classification/random_forest.py` | Random Forest ensemble using Bootstrap Aggregation (Bagging), random feature subsampling, Gini impurity, and majority voting. |
| 6 | Classification | `classification/naive_bayes.py` | Naive Bayes classifier supporting categorical features (Laplace smoothing) and numerical features (Gaussian likelihoods). |
| 7 | Classification | `classification/knn_classification.py` | K-Nearest Neighbors classifier computing manual Euclidean distances, sorting neighbors, and breaking ties deterministically. |
| 8 | Classification | `classification/logistic_regression.py` | Binary Logistic Regression with numerically stable Sigmoid activation, Binary Cross-Entropy loss, and Gradient Descent. |
| 9 | Neural Networks | `neural_networks/ann_backpropagation.py` | 2-layer Multi-Layer Perceptron (Input -> Hidden -> Output) with Sigmoid activation, MSE loss, and manual Backpropagation. |
| 10 | Clustering | `clustering/kmeans.py` | K-Means clustering with Euclidean distance, iteration-wise centroid updates, WCSS inertia, and empty-cluster recovery. |
| 11 | Clustering | `clustering/kmedoids.py` | K-Medoids (PAM) clustering using actual data points as medoids and iterative swap optimization. |
| 12 | Clustering | `clustering/single_link.py` | Agglomerative Hierarchical Clustering using Single Linkage ($\min$ pairwise distance). |
| 13 | Clustering | `clustering/complete_link.py` | Agglomerative Hierarchical Clustering using Complete Linkage ($\max$ pairwise distance). |
| 14 | Clustering | `clustering/average_link.py` | Agglomerative Hierarchical Clustering using Average Linkage (UPGMA mean pairwise distance). |
| 15 | Clustering | `clustering/dbscan.py` | Density-Based Spatial Clustering (DBSCAN) identifying Core, Border, and Noise points using $\varepsilon$ and $\text{MinPts}$. |
| 16 | Dimensionality Reduction | `dimensionality_reduction/pca.py` | Principal Component Analysis (PCA) via mean-centering, manual covariance matrix, and Jacobi eigenvalue/eigenvector decomposition. |

---

## Technologies Used

- **Python 3.8+** (tested on Python 3.10)
- **Standard Library only** (`math`, `random`, `collections`) for all 16 practicals — zero dependency on `scikit-learn` or other ML libraries.

---

## Installation

1. Clone or open the repository directory:
   ```bash
   cd Machine-Learning-Practicals
   ```
2. (Optional) Create and activate a virtual environment, then install `requirements.txt`:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

---

## How to Run

Each practical is independently executable from the repository root:

```bash
# Regression
python regression/linear_regression.py
python regression/multiple_linear_regression.py
python regression/polynomial_regression.py

# Classification
python classification/decision_tree.py
python classification/random_forest.py
python classification/naive_bayes.py
python classification/knn_classification.py
python classification/logistic_regression.py

# Neural Networks
python neural_networks/ann_backpropagation.py

# Clustering
python clustering/kmeans.py
python clustering/kmedoids.py
python clustering/single_link.py
python clustering/complete_link.py
python clustering/average_link.py
python clustering/dbscan.py

# Dimensionality Reduction
python dimensionality_reduction/pca.py
```

Plain terminal-output screenshots for all 16 practicals are saved as `assets/output_01.png` through `assets/output_16.png`.

---

## Example Terminal Interaction

```text
=================================================================
       SIMPLE LINEAR REGRESSION (OLS - FROM SCRATCH)
=================================================================
Enter number of records (minimum 2): 4
Enter feature name (X) [default: X]: Study_Hours
Enter target name (Y) [default: Y]: Marks

Enter 4 data points:
Record 1:
  Study_Hours: 2
  Marks: 50
Record 2:
  Study_Hours: 4
  Marks: 65
Record 3:
  Study_Hours: 6
  Marks: 80
Record 4:
  Study_Hours: 8
  Marks: 95
...
Equation       : Marks = 35.0000 + 7.5000 * Study_Hours
R^2 Score      : 1.000000
Enter a new Study_Hours value to predict Marks: 5
Predicted Marks for Study_Hours = 5.0000 -> 72.5000
```

---

## Why From Scratch?

Implementing each algorithm manually using loops, lists, dictionaries, and explicit mathematical formulas builds a clear understanding of:
- How closed-form solutions (OLS, Normal Equation) compare with iterative optimization (Gradient Descent, Backpropagation).
- How impurity and information metrics (Entropy, Information Gain, Gini Impurity) drive tree splits.
- How distance metrics and density thresholds govern unsupervised grouping.
- How covariance matrices and eigenvectors reduce feature dimensionality in PCA.
