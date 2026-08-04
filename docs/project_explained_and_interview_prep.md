# Causal Uplift Modeling for Customer Targeting — Full Project Explained

This is a beginner-friendly, line-by-line walkthrough of your entire team project, plus an interview-prep question bank. It's organized so you can read it top to bottom, or jump straight to your teammate's section.

---

## 1. The Big Picture — What Is This Project, Really?

Imagine a company wants to run a marketing campaign (send emails, give discounts) to customers. The naive question is: **"Who is likely to buy?"** But that's the wrong question, because some of those people would have bought *anyway*, campaign or not. Spending money contacting them is wasted.

The right question is: **"Whose behavior will actually change *because* we contacted them?"**

Answering that well requires three stages, and your team split the work into exactly these three stages:

```
RAW CUSTOMER DATA
      │
      ▼
┌─────────────────────────────┐
│ STAGE 1: Representation      │   ← Vanisha
│ Learning (PCA + GMM + EM)    │
│ Turns messy raw features     │
│ into a clean, compact,       │
│ meaningful feature set       │
└─────────────────────────────┘
      │  (clean features z)
      ▼
┌─────────────────────────────┐
│ STAGE 2: Probabilistic       │   ← Ayushi (matches your .py file)
│ Prediction + Calibration     │
│ Turns features into reliable │
│ probabilities: "this         │
│ customer has a TRUE 70%      │
│ chance of responding"        │
└─────────────────────────────┘
      │  (calibrated probability p_cal)
      ▼
┌─────────────────────────────┐
│ STAGE 3: Causal Uplift       │   ← Madhu
│ Modeling (T-Learner)         │
│ Answers: "will contacting    │
│ THIS customer actually       │
│ change their behavior?"      │
└─────────────────────────────┘
      │
      ▼
RANKED LIST OF CUSTOMERS TO TARGET (maximizing real profit)
```

Ayushi's PDF report is the **integrator** — it describes all three stages end-to-end and is basically the "master report" that ties Vanisha's and Madhu's individual work together, plus her own probability/calibration section (Section 4 of her report matches your uploaded `.py` file almost line-for-line).

---

## 2. Prerequisite Concepts (Explained Like You're New to This)

Before the code makes sense, you need these building blocks. Skim this section once, then refer back whenever a term confuses you later.

### 2.1 What is a "feature"?
A feature is just a measurable number describing something. For a customer: age, income, how much they spent last month, how many days since their last purchase. A "feature matrix" `X` is a big spreadsheet: rows = customers, columns = features.

### 2.2 Why do we standardize/scale data?
If one feature is "income" (values like 50,000) and another is "number of purchases" (values like 3), any algorithm that computes distances or variances will be totally dominated by income just because its numbers are bigger — not because it's more important. **Standardization** rescales every feature to have mean 0 and standard deviation 1:
```
x_scaled = (x - mean) / standard_deviation
```
Now every feature contributes on equal footing.

### 2.3 What is dimensionality reduction / PCA?
If you have 12 correlated features (e.g., "total spend" and "average order value" are related), you don't really have 12 independent pieces of information — you have redundancy. **PCA (Principal Component Analysis)** finds new "summary axes" (principal components) that capture the maximum spread (variance) in the data using the fewest numbers possible. Think of it like folding a flat map instead of carrying a giant 3D globe — you lose a little detail but keep almost all the useful shape, in far less space.

### 2.4 What is clustering, and why GMM instead of K-Means?
Clustering groups similar data points together. **K-Means** forces every point into exactly one circular-shaped group (hard assignment). Real customers are messier — someone can be "70% typical big spender, 30% at-risk churner" at the same time. A **Gaussian Mixture Model (GMM)** models the data as a mix of several bell-curve-shaped (Gaussian) clusters and gives every point a *probability* of belonging to each cluster (soft assignment) instead of forcing a single hard label.

### 2.5 What is the EM (Expectation-Maximization) Algorithm?
This is the *engine* that fits a GMM. It's a chicken-and-egg problem: to know each cluster's shape (mean, spread), you need to know which points belong to it — but to know which points belong to it, you need to already know its shape. EM solves this by alternating:
- **E-step (Expectation):** "Given my current guess of cluster shapes, what's the probability each point belongs to each cluster?"
- **M-step (Maximization):** "Given those probabilities, update the cluster shapes (mean, covariance, weight) to better fit the data."
Repeat until the fit stops improving (log-likelihood barely changes). This is exactly what `GaussianMixture.fit()` does internally in scikit-learn.

### 2.6 What is BIC, and why do we need it?
When using GMM, you must choose how many clusters (`K`) to use. Too few → you merge genuinely different customer types together (underfitting). Too many → you start treating noise as if it were meaningful structure (overfitting), and the model gets needlessly complex. The **Bayesian Information Criterion (BIC)** is a score that rewards a good fit but *penalizes* extra complexity (more clusters = more parameters = bigger penalty). You try K = 2, 3, 4... and pick whichever K gives the **lowest** BIC.

### 2.7 What is "feature augmentation"?
Instead of throwing away the PCA components after clustering, or replacing them with a single cluster label ("Cluster 3"), you glue together the PCA components **and** the GMM's soft cluster probabilities into one wide feature matrix. This gives the next stage (the classifier) much richer information than a single categorical label would.

### 2.8 What is Logistic Regression?
A simple, interpretable classifier that estimates the probability of an outcome (e.g., "will respond") as a sigmoid (S-shaped curve) function of a weighted sum of the inputs:
```
P(Y=1 | x) = 1 / (1 + e^-(w·x + b))
```
It's linear underneath (a straight-line decision boundary in feature space) but the sigmoid squashes the output into a valid probability between 0 and 1.

### 2.9 What is Random Forest?
An ensemble (a "forest") of many decision trees, each trained on a random sample of the data and a random subset of features. Each tree votes, and the forest averages the votes. This captures non-linear relationships that logistic regression can't, and tends to be more accurate, but it's more of a "black box."

### 2.10 What does "the model's probabilities are not calibrated" mean?
A Random Forest might output `0.9` as "the probability of response" — but that number isn't necessarily a *true* probability. If you gather every customer the model scored around 0.9, in reality maybe only 60% of them actually respond. That's **miscalibration** — the raw score is more like a ranking score than a genuine probability. This matters a lot for business decisions (e.g., "only target if true probability > 30%") because you need the number to actually mean what it says.

### 2.11 What is calibration (Platt Scaling / Isotonic Regression)?
Both are **post-processing** steps that take a model's raw, possibly-distorted scores and remap them onto genuinely reliable probabilities, using a separate held-out validation set:
- **Platt Scaling**: fits a small logistic regression *on top of* the raw scores: `p_calibrated = sigmoid(A * raw_score + B)`. Assumes the miscalibration has a smooth, S-shaped pattern.
- **Isotonic Regression**: fits a flexible non-decreasing step-function instead — more powerful, but needs more data to avoid overfitting.

### 2.12 Evaluation metrics: ROC-AUC, Log Loss, Brier Score
- **ROC-AUC**: measures if the model *ranks* positives above negatives correctly. It does NOT care whether the actual probability values are correct — only the ordering. This is why calibration doesn't change AUC at all.
- **Log Loss (cross-entropy)**: heavily penalizes confident-but-wrong predictions. Lower is better. This DOES care about calibration.
- **Brier Score**: mean squared error between predicted probability and the actual 0/1 outcome. Lower is better (0 = perfect).

### 2.13 What is causal inference, and why is it different from prediction?
Prediction answers: "Given what I know about this person, what's the chance they'll buy?" Causation answers: "If I *change* something (like sending them an email), how much does that *change* their chance of buying?" These are very different questions. A person can have a high predicted probability of buying and *zero* causal uplift from your campaign (they were buying anyway).

### 2.14 Potential Outcomes and ITE/CATE
For each customer, imagine two parallel universes:
- `Y(1)` = would they buy if we treat/contact them?
- `Y(0)` = would they buy if we don't contact them?

The **Individual Treatment Effect** is `ITE = Y(1) - Y(0)`. The catch: we can only ever observe ONE of these two outcomes for any real customer (you either contact them or you don't) — this is called the **fundamental problem of causal inference**. So instead we estimate an average over similar customers, the **Conditional Average Treatment Effect (CATE)**:
```
CATE(x) = E[Y(1) - Y(0) | X = x] = P(Y=1|T=1, X=x) - P(Y=1|T=0, X=x)
```

### 2.15 The Four Customer Segments
| Segment | Buys if contacted? | Buys if NOT contacted? | Uplift |
|---|---|---|---|
| Persuadables | Yes | No | High positive — **target these** |
| Sure Things | Yes | Yes | ~0 — wasted spend if targeted |
| Lost Causes | No | No | ~0 — wasted spend if targeted |
| Do-Not-Disturbs | No | Yes | Negative — **targeting HURTS** |

### 2.16 What is a T-Learner?
The simplest way to estimate CATE: train **two separate models**.
- Model μ₁: trained ONLY on customers who were contacted (treatment group) → predicts P(buy | contacted)
- Model μ₀: trained ONLY on customers who were NOT contacted (control group) → predicts P(buy | not contacted)

Then for any customer: `uplift = μ1.predict(x) - μ0.predict(x)`.

### 2.17 Policy learning / profit threshold
Once you have an uplift score for every customer, you don't target everyone with uplift > 0 — contacting costs money (`C`), and a conversion earns revenue (`R`). You only want to target if the *expected* incremental revenue beats the cost:
```
Target customer if: uplift(x) × R − C > 0   →  uplift(x) > C/R
```
This threshold `θ* = C/R` is the profit-maximizing cutoff.

---

## 3. Team Roles Summary

| Member | Report/File | Stage | Core techniques |
|---|---|---|---|
| **Vanisha Kandhway** (IMH/10029/22) | `Representation_Learning_Report...docx` + `representation_learning.ipynb` | Stage 1: Representation Learning | Standardization, PCA, GMM, EM Algorithm, BIC model selection, Feature Augmentation |
| **Ayushi Singh** (IMH/10055/22) | `machinelearning_report_ayushi.pdf` + `prediction_and_calibaration.py` | Stage 2 (own work) + overall integration report for all 3 stages | Logistic Regression, Random Forest, Platt Scaling calibration, ROC-AUC/Log Loss/Brier Score |
| **Madhu** | `uplift_modeling_report_madhu.docx` | Stage 3: Causal Uplift Modeling | Potential Outcomes framework, T-Learner (two Random Forests), Uplift Curve/Qini, Profit-vs-Threshold policy learning, 4-segment customer taxonomy |

Ayushi's PDF is unique in that it is the "umbrella" report — Sections 3, 4, and 5 of her paper correspond respectively to Vanisha's, her own, and Madhu's individual deep-dive reports, integrated into a single pipeline story (Section 6 in her report: "Integrated Multi-Stage Pipeline").

---

## 4. PART A — Vanisha's Work: Representation Learning (line-by-line)

This walks through `representation_learning.ipynb`, cell by cell.

### Cell 1 — Kaggle API setup
```python
import os
os.makedirs('/root/.kaggle', exist_ok=True)
with open('/root/.kaggle/kaggle.json', 'w') as f:
    f.write('{"username":"vanishakandhway","key":"KGAT_3ef4ed49d5b189070fc88f45e05bccc2"}')
!chmod 600 /root/.kaggle/kaggle.json
!pip install kaggle -q
```
- `os.makedirs(..., exist_ok=True)`: creates the hidden folder Kaggle's command-line tool expects for credentials; `exist_ok=True` means "don't error if it already exists."
- The `with open(...) as f: f.write(...)` block writes a small JSON file containing a Kaggle username and API key — this is literally the login credentials Kaggle's CLI needs to download datasets programmatically.
- `!chmod 600 ...`: a shell command (the `!` runs it in the underlying terminal, a Colab/Jupyter trick) that restricts the credentials file so only the owner can read/write it — required by Kaggle's API for security.
- `!pip install kaggle -q`: installs the `kaggle` Python package quietly (`-q` = quiet, less log spam).

⚠️ **Security note**: this notebook has a real API key hard-coded in plain text. In a real project you'd read this from an environment variable or a `.env` file instead of pasting it into a notebook that might get shared or pushed to GitHub.

### Cell 2 — Download the dataset
```python
!kaggle datasets download -d carrie1/ecommerce-data --unzip
import os
for f in os.listdir():
    if f.endswith('.csv'):
        print(f)
```
- `!kaggle datasets download -d carrie1/ecommerce-data --unzip`: downloads the "E-Commerce Data" Kaggle dataset and unzips it automatically into the current folder.
- The `for` loop just lists any `.csv` files that landed in the working directory, so you can confirm the download worked and see the exact filename.

### Cell 3 — Load the raw data
```python
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('data.csv', encoding='latin-1')
print("Shape:", df.shape)
df.head()
```
- `warnings.filterwarnings('ignore')`: silences non-critical warning messages so the notebook output stays clean.
- `pd.read_csv('data.csv', encoding='latin-1')`: loads the CSV into a pandas DataFrame. `encoding='latin-1'` is needed because this particular UK e-commerce dataset has special characters (e.g., in product descriptions) that aren't valid UTF-8 — Latin-1 (aka ISO-8859-1) can read almost any byte without crashing.
- `df.shape`: prints `(rows, columns)` — a quick sanity check on data size.
- `df.head()`: shows the first 5 rows so you can visually confirm the columns look right.

### Cell 4 — Clean the data and engineer RFM-style features
```python
df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]

df['TotalSpend'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

snapshot_date = df['InvoiceDate'].max()

customer_df = df.groupby('CustomerID').agg(
    Recency        = ('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency      = ('InvoiceNo', 'nunique'),
    Monetary       = ('TotalSpend', 'sum'),
    AvgOrderValue  = ('TotalSpend', 'mean'),
    TotalItems     = ('Quantity', 'sum'),
    UniqueProducts = ('StockCode', 'nunique'),
).reset_index()
```
Line by line:
- `df.dropna(subset=['CustomerID'])`: removes any row where `CustomerID` is missing — you can't build a customer-level profile for a transaction with no customer attached.
- `df[~df['InvoiceNo'].astype(str).str.startswith('C')]`: invoice numbers starting with `'C'` are cancellations/refunds in this dataset. `.astype(str)` ensures it's treated as text, `.str.startswith('C')` finds them, and the leading `~` means "NOT" — so this keeps only genuine (non-cancelled) purchases.
- `df[df['Quantity'] > 0]` and `df[df['UnitPrice'] > 0]`: removes bad/negative or zero-quantity/price rows (data entry errors or returns).
- `df['TotalSpend'] = df['Quantity'] * df['UnitPrice']`: creates a new column — the money value of that single line-item.
- `pd.to_datetime(df['InvoiceDate'])`: converts the date column from plain text into a real datetime object so date math (subtraction) works correctly.
- `snapshot_date = df['InvoiceDate'].max()`: picks the most recent date in the whole dataset as a fixed "today" reference point for computing recency.
- `df.groupby('CustomerID').agg(...)`: this is the heart of feature engineering — it collapses many transaction rows into ONE row per customer, computing:
  - **Recency** = `(snapshot_date - x.max()).days` → days since their most recent purchase (smaller = more recently active).
  - **Frequency** = `nunique` invoices → how many separate orders they placed.
  - **Monetary** = `sum` of TotalSpend → how much money they spent in total.
  - **AvgOrderValue** = `mean` of TotalSpend → average value per transaction line.
  - **TotalItems** = `sum` of Quantity → total units purchased.
  - **UniqueProducts** = `nunique` StockCode → product variety they bought.
- `.reset_index()`: turns `CustomerID` (which becomes the grouping index) back into a normal column.

This is a classic **RFM (Recency, Frequency, Monetary)** feature engineering pattern used everywhere in marketing analytics.

### Cell 5 — Standardize and apply PCA
```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

X_raw = customer_df.drop('CustomerID', axis=1).values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"Original features: {X_raw.shape[1]}")
print(f"PCA components selected: {X_pca.shape[1]}")
print(f"Variance explained per component: {pca.explained_variance_ratio_.round(3)}")
print(f"Cumulative variance: {np.cumsum(pca.explained_variance_ratio_).round(3)}")
```
- `customer_df.drop('CustomerID', axis=1).values`: drops the ID column (it's an identifier, not a predictive feature) and converts the remaining DataFrame to a plain NumPy array `X_raw`, shape `(n_customers, 6)`.
- `StandardScaler()` then `.fit_transform(X_raw)`: `fit` computes each column's mean and standard deviation from this data, and `transform` applies `(x - mean)/std` to every value — this is the standardization from Section 2.2 above. `fit_transform` does both in one call.
- `PCA(n_components=0.95, random_state=42)`: here `n_components=0.95` is a special trick in scikit-learn — instead of specifying a fixed number of components, it means "automatically pick however many components are needed to retain 95% of the total variance." `random_state=42` fixes the internal randomness so results are reproducible.
- `.fit_transform(X_scaled)`: learns the principal component directions from the scaled data and immediately projects the data onto them, producing `X_pca` — the compact, denoised latent representation.
- `pca.explained_variance_ratio_`: an array telling you what fraction of total variance each individual component captures (e.g., `[0.41, 0.22, 0.14, ...]`).
- `np.cumsum(...)`: running total of that array, so you can see when it crosses the 95% threshold.

The plotting code right after (`plt.bar`, `plt.step`, `plt.axhline`) draws the classic "scree plot" — bars for individual variance explained, a red step-line for cumulative variance, and a dashed gray line marking the 95% cutoff, purely for visual confirmation.

### Cell 6 — Choose the number of GMM clusters via BIC
```python
from sklearn.mixture import GaussianMixture

bic_scores = []
aic_scores = []
k_range = range(2, 11)

for k in k_range:
    gmm = GaussianMixture(n_components=k, covariance_type='full',
                          random_state=42, n_init=5)
    gmm.fit(X_pca)
    bic_scores.append(gmm.bic(X_pca))
    aic_scores.append(gmm.aic(X_pca))
    print(f"K={k}:  BIC={gmm.bic(X_pca):.2f}   AIC={gmm.aic(X_pca):.2f}")

optimal_k = list(k_range)[np.argmin(bic_scores)]
```
- `k_range = range(2, 11)`: tries every candidate cluster count from 2 to 10.
- Inside the loop: `GaussianMixture(n_components=k, covariance_type='full', random_state=42, n_init=5)` builds a GMM with `k` clusters. `covariance_type='full'` lets each cluster have its own arbitrary elliptical shape (most flexible option — see Section 2.4/2.5). `n_init=5` means: run the whole EM fitting procedure 5 separate times with different random starting points, and keep the run with the best log-likelihood — this guards against EM getting stuck in a bad local optimum.
- `gmm.fit(X_pca)`: runs the actual EM algorithm (E-step/M-step loop from Section 2.5) on the PCA-reduced data until convergence.
- `gmm.bic(X_pca)` and `gmm.aic(X_pca)`: scikit-learn computes the BIC/AIC scores for you automatically, based on the fitted model's log-likelihood and parameter count.
- `bic_scores.append(...)`: stores the score for this `k` so we can compare across all `k` values afterward.
- `optimal_k = list(k_range)[np.argmin(bic_scores)]`: `np.argmin` finds the *index* of the smallest BIC score in the list; that index is used to look up the corresponding `k` value from `k_range`. This is literally "pick the K with the lowest BIC," from Section 2.6.

The plotting code after draws BIC (blue) and AIC (orange dashed) curves against K, with a red vertical line marking the chosen optimal K.

### Cell 7 — Fit the final GMM and extract soft probabilities
```python
gmm_final = GaussianMixture(
    n_components=optimal_k,
    covariance_type='full',
    max_iter=200,
    random_state=42,
    n_init=10
)
gmm_final.fit(X_pca)

labels = gmm_final.predict(X_pca)
proba_matrix = gmm_final.predict_proba(X_pca)
```
- Same idea as before, but now fit ONE final GMM using the winning `optimal_k`, with `n_init=10` (even more restarts, since this is the model you're actually keeping) and `max_iter=200` (cap on EM iterations before giving up if it hasn't converged).
- `gmm_final.predict(X_pca)`: returns the **hard** cluster label (single integer 0, 1, 2...) for each customer — whichever cluster has the highest probability.
- `gmm_final.predict_proba(X_pca)`: returns the full **soft** probability matrix, shape `(n_customers, K)` — e.g., `[0.7, 0.2, 0.1]` for a customer who's mostly-but-not-entirely in cluster 0. This is the key output EM was built to compute (Section 2.4/2.5).
- `gmm_final.converged_` and `gmm_final.n_iter_` (printed afterward): tell you whether EM successfully converged and how many E/M iterations it actually took.

### Cell 8 — Build the augmented feature matrix
```python
X_augmented = np.hstack([X_pca, proba_matrix])

pca_cols  = [f'PC{i+1}' for i in range(X_pca.shape[1])]
gmm_cols  = [f'Cluster_{i+1}_Prob' for i in range(optimal_k)]
all_cols  = pca_cols + gmm_cols

augmented_df = pd.DataFrame(X_augmented, columns=all_cols)
augmented_df.insert(0, 'CustomerID', customer_df['CustomerID'].values)
```
- `np.hstack([X_pca, proba_matrix])`: "horizontal stack" — glues the PCA components and the GMM cluster probabilities side by side into one wide matrix (this is exactly the "Feature Augmentation" concept from Section 2.7).
- The two list comprehensions build human-readable column names like `PC1, PC2, ... Cluster_1_Prob, Cluster_2_Prob, ...` instead of meaningless numeric indices.
- `pd.DataFrame(X_augmented, columns=all_cols)`: wraps the raw NumPy array back into a labeled pandas table.
- `.insert(0, 'CustomerID', ...)`: puts the customer ID back as the very first column for readability/joining purposes later.

### Cell 9 — Profile each cluster in business terms
```python
profile_df = customer_df.copy()
profile_df['Cluster'] = labels

cluster_profile = profile_df.groupby('Cluster').agg(
    Count      = ('CustomerID', 'count'),
    Avg_Recency   = ('Recency', 'mean'),
    Avg_Frequency = ('Frequency', 'mean'),
    Avg_Monetary  = ('Monetary', 'mean'),
    Avg_OrderVal  = ('AvgOrderValue', 'mean'),
).round(1)

cluster_profile['% of Customers'] = (
    cluster_profile['Count'] / cluster_profile['Count'].sum() * 100
).round(1)
```
- Attaches the hard cluster labels back onto the original (unscaled, human-readable) customer table, then groups by cluster and averages each raw feature — this translates abstract cluster numbers back into plain-English profiles like "Cluster 1 = high spenders who buy often."
- The last block computes what percentage of the total customer base each cluster represents.

### Cell 10 — Visualize clusters
```python
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', alpha=0.5, s=10)
```
Plots every customer as a point using their first two PCA components as x/y coordinates, colored by cluster label — a 2D snapshot of how well-separated the clusters are.

### Cell 11 — Prove the augmented features actually help
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

Y = labels

score_raw = cross_val_score(RandomForestClassifier(random_state=42), X_scaled, Y, cv=5).mean()
score_pca = cross_val_score(RandomForestClassifier(random_state=42), X_pca, Y, cv=5).mean()
score_aug = cross_val_score(RandomForestClassifier(random_state=42), X_augmented, Y, cv=5).mean()
```
- `Y = labels`: uses the GMM cluster label as a stand-in target, purely to test "how easy is it for a downstream classifier to recover these clusters from each version of the features?" — a proxy benchmark for feature quality.
- `cross_val_score(model, X, Y, cv=5)`: trains and tests the given model 5 separate times on 5 different splits of the data (5-fold cross-validation) and returns the accuracy from each fold; `.mean()` averages them into one number.
- Comparing `score_raw` vs `score_pca` vs `score_aug` shows whether adding GMM soft-probabilities on top of PCA (`X_augmented`) genuinely improves how learnable the structure is, compared to raw features alone or PCA alone — this is the empirical justification for the whole "Feature Augmentation" idea.

---

## 5. PART B — Ayushi's Work: Probabilistic Prediction & Calibration (line-by-line)

This walks through `prediction_and_calibaration (1).py`.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
```
Standard imports: data splitting, the two classifier types (Section 2.8/2.9), the calibration wrapper class, and the three evaluation metrics (Section 2.12).

```python
# X_final → final features (PCA + GMM)
# y → target variable
```
These comments confirm the hand-off point in the pipeline: `X_final` is expected to be Vanisha's `X_augmented` output from Stage 1, and `y` is the actual business outcome label (e.g., did the customer respond, 0/1).

### Step 1 — Train/test split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42
)
```
- `train_test_split`: randomly splits the data — 80% for training, `test_size=0.2` reserves 20% purely for evaluation, so the model is judged on data it has never seen. `random_state=42` makes the split reproducible.

### Step 2 — Train two base models
```python
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_probs = lr.predict_proba(X_test)[:, 1]
```
- `LogisticRegression(max_iter=1000)`: creates the model; `max_iter=1000` raises the cap on optimization iterations (the default of 100 sometimes isn't enough for the underlying solver to converge, especially with many features).
- `.fit(X_train, y_train)`: trains it — internally, this finds the weight vector `w` and bias `b` that best fit `P(Y=1|x) = sigmoid(w·x+b)` on the training data.
- `.predict_proba(X_test)`: returns a 2-column array — column 0 = P(class 0), column 1 = P(class 1). `[:, 1]` slices out just the "probability of positive class" column, since that's what we care about (will they respond = 1).

```python
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_test)[:, 1]
```
- Same pattern, but for Random Forest. `n_estimators=200` means the forest is built from 200 individual decision trees, each voting; more trees generally means more stable (though slower) predictions.

### Step 3 — Calibrate the Random Forest (the core of this file)
```python
calibrated_rf = CalibratedClassifierCV(
    estimator=rf,
    method='sigmoid',
    cv=5
)
calibrated_rf.fit(X_train, y_train)
calibrated_probs = calibrated_rf.predict_proba(X_test)[:, 1]
```
- `CalibratedClassifierCV`: a scikit-learn wrapper that takes an existing classifier and produces a *new*, calibrated version of it.
- `estimator=rf`: the base model to calibrate (here, the already-defined Random Forest object).
- `method='sigmoid'`: tells it to use **Platt Scaling** (Section 2.11) rather than isotonic regression — fits a small logistic curve on top of the raw RF scores.
- `cv=5`: internally, this performs 5-fold cross-validation — it trains the base RF and fits the calibration mapping on *different* folds each time (so the calibration step never sees the same data it was calibrated on), then averages the results. This prevents data leakage between "learning to predict" and "learning to calibrate."
- `.fit(X_train, y_train)`: runs that whole cross-validated calibration process.
- `.predict_proba(X_test)[:, 1]`: gets the final, calibrated probability of the positive class on the held-out test set.

### Step 4 — Evaluate before vs. after calibration
```python
print("Log Loss (RF):", log_loss(y_test, rf_probs))
print("Brier Score (RF):", brier_score_loss(y_test, rf_probs))
print("ROC AUC (RF):", roc_auc_score(y_test, rf_probs))

print("Log Loss (Calibrated):", log_loss(y_test, calibrated_probs))
print("Brier Score (Calibrated):", brier_score_loss(y_test, calibrated_probs))
print("ROC AUC (Calibrated):", roc_auc_score(y_test, calibrated_probs))
```
- `log_loss(y_true, y_pred_proba)`: computes the log loss / cross-entropy formula from Section 2.12 — how confidently wrong the predictions are, on average.
- `brier_score_loss(...)`: computes mean squared error between predicted probabilities and actual 0/1 outcomes.
- `roc_auc_score(...)`: computes the ranking-quality metric — and as explained in Section 2.12, you should expect this number to stay **the same** before and after calibration, because calibration only rescales the probability values, it never changes their relative order.

### Step 5 — Output
```python
print("\nSample calibrated probabilities:")
print(calibrated_probs[:10])
```
Just prints the first 10 calibrated probability values as a sanity check that they look like reasonable numbers between 0 and 1.

---

## 6. PART C — Madhu's Work: Causal Uplift Modeling with a T-Learner

Madhu's report is a theory/methodology-heavy report (no attached code cells), so here is the concept explained step by step, alongside example code showing how her described T-Learner would actually be implemented — matching her Section 6/7 methodology exactly.

### Step-by-step explanation of what she built

1. **Dataset**: the public "Customer Personality Analysis" dataset (2,240 customers, ~29 raw features: income, recency, category spend, purchase-channel counts, demographics).
2. **Missing data**: only `Income` had missing values (24 rows, ~1%). She used **median imputation** rather than mean, because income is right-skewed (a few very high earners would drag the mean up) — the median is more robust to that skew.
3. **Feature engineering (RFM)**: computed `Age = 2024 - Year_Birth`, `Frequency = sum of purchase counts across channels`, `Monetary = sum of category spend`, plus a `HasChildren` flag and ordinally-encoded `Education`.
4. **Treatment variable construction**: since this isn't from a true randomized experiment, she defined `T=1` (treated) if the customer accepted *any* of five historical campaigns, and `T=0` (control) otherwise. This is a real limitation she explicitly calls out in Section 13 — it's an observational proxy, not a true random assignment, so there's a risk of confounding (see the note below).
5. **T-Learner training**: split the data into the treated group (`T=1`, ~660 customers) and control group (`T=0`, ~1,553 customers), and train a **separate Random Forest for each group**:
   - `μ1` trained only on treated customers → predicts P(buy | contacted)
   - `μ0` trained only on control customers → predicts P(buy | not contacted)
   - Hyperparameters: `n_estimators=300, max_depth=8, min_samples_leaf=10, max_features='sqrt', class_weight='balanced'` (the `balanced` weighting compensates for the fact that "did buy" is a minority class).
6. **Uplift score**: for every customer, `uplift(x) = μ1.predict_proba(x) - μ0.predict_proba(x)`.
7. **Diagnostics**: she plots (a) the uplift score distribution (most customers cluster near 0 — treatment-neutral — with a smaller positive tail of persuadables and a small negative tail of do-not-disturbs), (b) the Uplift/Qini curve (cumulative gain from targeting the top X% by uplift score, compared to random targeting), and (c) profit vs. threshold.
8. **Policy learning**: derives the profit-maximizing rule `target if uplift(x) ≥ θ*` where `θ* = Cost/Revenue` (Section 2.17 above) — in her numbers, `θ* ≈ 0.05` using `R=$100, C=$5`.
9. **Segmentation**: labels customers into Persuadables / Sure Things / Lost Causes / Do-Not-Disturbs (Section 2.15 above) using the combination of uplift score and observed behavior.

### Example implementation matching her described methodology

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Split by treatment group
treated = df[df['T'] == 1]
control = df[df['T'] == 0]

X_treated, y_treated = treated[feature_cols], treated['Y']
X_control, y_control = control[feature_cols], control['Y']

# Train/test split within each group
Xt_train, Xt_test, yt_train, yt_test = train_test_split(X_treated, y_treated, test_size=0.2, random_state=42)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_control, y_control, test_size=0.2, random_state=42)

# Two independent models — this IS the "T" in T-Learner
mu1 = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                              max_features='sqrt', class_weight='balanced', random_state=42)
mu1.fit(Xt_train, yt_train)

mu0 = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                              max_features='sqrt', class_weight='balanced', random_state=42)
mu0.fit(Xc_train, yc_train)

# Uplift score for every customer in the FULL dataset
p1 = mu1.predict_proba(df[feature_cols])[:, 1]   # P(buy | contacted)
p0 = mu0.predict_proba(df[feature_cols])[:, 1]   # P(buy | not contacted)
uplift = p1 - p0

# Policy: target only if uplift clears the cost/revenue threshold
R, C = 100, 5
theta_star = C / R
targets = df[uplift >= theta_star]
```
- `df[df['T'] == 1]` / `df[df['T'] == 0]`: boolean filtering — splits the dataframe rows into treated vs. control subsets based on the treatment column.
- Two identical-architecture `RandomForestClassifier`s are trained completely independently — one never sees the other's data. This independence is exactly what "T-Learner" (Two-model Learner) means.
- `mu1.predict_proba(df[feature_cols])[:, 1]`: crucially, once trained, **both** models are applied to the **entire** dataset (not just their own training subgroup) — you want to know "what would this control-group customer's probability have been *if* they'd been treated," which is a counterfactual prediction using the treated model.
- `uplift = p1 - p0`: the CATE estimate for every customer (Section 2.14/2.16).
- The last three lines implement the policy rule from Section 2.17 — filtering to only the customers worth contacting.

### ⚠️ A limitation worth understanding for interviews
Because `T` here is *not* from a randomized experiment (it's "did they respond to a past campaign"), there's a real risk that treated and control customers differ in **unobserved** ways (e.g., brand loyalty) that also affect the outcome — this violates the "unconfoundedness" assumption the whole CATE estimate depends on. Madhu explicitly flags this in her Limitations section — it's one of the strongest, most likely interview questions on this project (see below).

---

## 7. How All Three Stages Connect (Ayushi's Integration)

| Stage | Input | Output |
|---|---|---|
| 1. Representation (Vanisha) | raw features `x ∈ R^d` | augmented embedding `z ∈ R^k` (PCA + GMM probs) |
| 2. Probabilistic + Calibration (Ayushi) | `z` | calibrated probability `p_cal ∈ [0,1]` |
| 3. Causal Uplift (Madhu) | `p_cal` (or the same feature set) + treatment flag `T` | uplift score `τ(x)`, ranked target list |

The key conceptual insight tying it together: a well-calibrated probability model alone still can't tell you *who to target* — it only tells you who is likely to buy, not who will buy *because* of your campaign. Stage 3 is what turns "prediction" into "decision."

---

## 8. Interview Question Bank

### A. Big-picture / conceptual
1. Walk me through your project end-to-end, in under 2 minutes.
2. Why do you need three separate stages instead of one big model?
3. What's the difference between prediction and causal inference, in your own words?
4. Why is "who is likely to buy" the wrong question for a marketing team to ask?
5. What business problem does uplift modeling solve that a regular classifier can't?
6. If you had to explain "calibration" to a non-technical stakeholder, how would you do it?
7. What would you change about this pipeline if you had another month to work on it?
8. Which stage of the pipeline was hardest to get right, and why?

### B. Representation Learning (PCA / GMM / EM / BIC)
9. Why do you standardize features before PCA? What happens if you skip it?
10. What does "95% variance retained" actually mean, geometrically?
11. What's the difference between PCA and an autoencoder? When would you prefer one over the other?
12. Why use GMM instead of K-Means for customer segmentation?
13. Explain the E-step and M-step of the EM algorithm in plain language.
14. Why isn't EM guaranteed to find the global optimum? How do you mitigate that in practice (`n_init`)?
15. What's the difference between `covariance_type='full'`, `'diagonal'`, `'tied'`, and `'spherical'` in GMM? What are the tradeoffs?
16. Why do you need BIC (or AIC) to pick the number of clusters? Why not just pick the K that gives the lowest error?
17. What's the difference between BIC and AIC, and when might they disagree?
18. What is "feature augmentation" here, and why keep the soft GMM probabilities instead of just the hard cluster label?
19. How would you validate that your clusters are actually meaningful, not just statistical artifacts?
20. What would happen if two features were perfectly correlated before you ran PCA?

### C. Probabilistic Modeling & Calibration
21. Why is Random Forest often poorly calibrated even though it's highly accurate (high AUC)?
22. Explain, mathematically, what "a model is well calibrated" means.
23. What's the difference between Platt Scaling and Isotonic Regression? When would you choose one over the other?
24. Why does calibration leave ROC-AUC unchanged but improve Log Loss and Brier Score?
25. Why do you need a separate held-out set for calibration instead of calibrating on the training data?
26. What does `cv=5` inside `CalibratedClassifierCV` actually do, and why does it matter?
27. If your business decision relies on comparing a raw score to a fixed threshold, why does calibration matter there specifically?
28. What are the risks of using Log Loss as your only evaluation metric?
29. In this project, why was Logistic Regression naturally well-calibrated while Random Forest wasn't?
30. How would you detect that a model is miscalibrated without waiting for calibration metrics — e.g., what plot would you draw? (Reliability diagram / calibration curve.)

### D. Causal Inference & Uplift Modeling
31. What is the "fundamental problem of causal inference," and why does it make uplift modeling hard?
32. Explain CATE vs. ITE.
33. What are SUTVA, unconfoundedness, and positivity — why does the T-Learner's validity depend on them?
34. Walk me through exactly how a T-Learner computes an uplift score, step by step.
35. What's the main weakness of the T-Learner compared to the X-Learner or S-Learner?
36. In this project, the treatment variable wasn't randomized — it was based on past campaign acceptance. Why is that a problem, and how would it bias the results?
37. Describe the four customer segments (Persuadables, Sure Things, Lost Causes, Do-Not-Disturbs) and why only Persuadables matter for targeting.
38. Why can a customer with a HIGH predicted response probability have LOW or even negative uplift?
39. What is the Qini coefficient, and how is it like AUC but for uplift models?
40. Derive the profit-maximizing targeting threshold θ* = C/R from first principles.
41. Why might targeting "Do-Not-Disturb" customers actively hurt the business?
42. If you had access to a true randomized A/B test instead of observational treatment data, what would change about your modeling approach?
43. What is a Causal Forest, and how does it differ from a T-Learner?
44. What's the difference between the class transformation method and the two-model (T-Learner) approach for uplift?
45. How would you explain "uplift modeling" to a marketing manager with no data science background, in one sentence?

### E. Statistics / Math Fundamentals
46. What is the difference between correlation and causation, with an example from this project?
47. Explain the bias-variance tradeoff and where it shows up in this project (e.g., Random Forest depth, number of GMM clusters).
48. What is overfitting, and what specific choices in this pipeline guard against it (e.g., `min_samples_leaf`, cross-validation, BIC penalty)?
49. What is class imbalance, and how does `class_weight='balanced'` address it?
50. Why do you split data into train/test (and sometimes a third calibration/validation set)? Why is data leakage dangerous here specifically?

### F. Implementation / Engineering
51. Why did you fix `random_state=42` everywhere? What would happen if you didn't?
52. What does `n_estimators=300` control in Random Forest, and what's the tradeoff of increasing it?
53. Why did the notebook use median imputation instead of dropping missing rows or using the mean?
54. If this dataset had 10 million rows instead of a few thousand, what would you change about this pipeline (e.g., algorithm choice, batch processing)?
55. How would you put this into production — what would a real-time or batch scoring pipeline look like?
56. How would you monitor this system after deployment to catch model drift or miscalibration over time?

### G. Ethics / Business Judgment
57. What fairness risks exist in uplift-based targeting? Could this system end up discriminating against a protected group indirectly?
58. How would you audit whether your uplift model's "Persuadables" segment is disproportionately from one demographic?
59. What privacy/data governance concerns apply to a system like this (e.g., GDPR, India's DPDP Act)?
60. If the model recommends NOT contacting a segment of customers, could that create fairness or access issues (e.g., systematically excluding a group from discounts)?

---

### Quick tips for the interview
- If asked to draw something on a whiteboard, the safest bet is the **pipeline diagram** in Section 1, or the **four-segment 2×2 grid** in Section 2.15 — both come up constantly in uplift modeling interviews.
- Be ready to say, out loud, the uplift formula: `U(x) = P(Y=1|T=1,x) − P(Y=1|T=0,x)` and the threshold rule `θ* = C/R` — these are the two most "quotable" equations in the whole project.
- The single most likely "gotcha" question is #36 above — the treatment variable isn't from a real randomized experiment. Own that limitation confidently; understanding *why* it matters is more impressive than pretending the pipeline is flawless.
