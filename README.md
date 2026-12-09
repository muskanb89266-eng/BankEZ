# BankShield – Banking Risk Intelligence & Predictive Analytics

BankShield is a modular, educational banking risk analytics dashboard built with Python, Streamlit, Scikit-learn, and Plotly. It demonstrates two independent supervised classification workflows—**Transaction Fraud Detection** and **Loan Default Prediction**—alongside **Unsupervised Anomaly Detection** (Isolation Forest) for unlabelled datasets.

> **Educational Prototype Notice:** BankShield is an analytical and educational prototype, not a production banking decision engine. Do not upload confidential real customer or financial records to a public Streamlit deployment.

---

## Key Objectives

- Explore and audit transaction and credit datasets for data quality, missingness, and duplicate records.
- Upload CSV and multi-worksheet Excel workbooks (`.xlsx` / `.xls`) with explicit single-worksheet selection.
- Map varied banking dataset schemas into canonical internal fields with strict alias validation.
- Train and evaluate **Logistic Regression**, **Decision Tree**, and **Random Forest** models using **leakage-free Scikit-learn pipelines** (imputation, encoding, and scaling fitted only on training data).
- Screen unlabelled datasets for unusual observations using **Isolation Forest** while clearly distinguishing anomaly scores from fraud probabilities.
- Analyze model trade-offs through interactive probability threshold exploration, feature importance, Logistic Regression coefficients, and False Positive / False Negative error review tables.

---

## Technology Stack

- **Python** (3.11+ recommended; verified on Python 3.15)
- **Streamlit** (`>=1.57.0`)
- **Pandas** & **NumPy**
- **Scikit-learn**
- **Plotly**
- **OpenPyXL** (`.xlsx`) & **xlrd** (`.xls`)
- **Pytest**

---

## Project Structure

```text
BankShield/
├── .streamlit/
│   └── config.toml                 # Banking navy/white theme configuration
├── .gitignore
├── app.py                          # Main Streamlit multipage entrypoint
├── README.md
├── requirements.txt
├── data/
│   ├── sample_banking_data.csv     # Synthetic labelled banking dataset (1,500 rows)
│   └── sample_banking_workbook.xlsx# Multi-sheet synthetic workbook (4 worksheets)
├── modules/
│   ├── __init__.py
│   ├── _supervised_base.py         # Shared supervised training & diagnostic UI helper
│   ├── overview.py                 # Page 1: Overview & dataset status
│   ├── data_upload.py              # Page 2: Upload, Excel worksheet picker, column mapper
│   ├── data_preprocessing.py       # Page 3: Quality profiling, missingness, pipeline settings
│   ├── fraud_detection.py          # Page 4: Supervised fraud classification (is_fraud)
│   ├── credit_default.py           # Page 5: Supervised default classification (loan_default)
│   ├── anomaly_detection.py        # Page 6: Unsupervised Isolation Forest screening
│   ├── model_comparison.py         # Page 7: Cross-model metric comparison & ranking
│   ├── model_insights.py           # Page 8: Coefficients, error analysis, threshold explorer
│   └── privacy_security.py         # Page 9: Privacy safeguards, limitations, session reset
├── utils/
│   ├── __init__.py
│   ├── state.py                    # Session state & stale-result invalidation helpers
│   ├── data_loader.py              # CSV / XLSX / XLS loading & column name cleaning
│   ├── column_mapper.py            # Alias detection & canonical schema mapping
│   ├── modeling.py                 # Leakage-free pipelines, metrics, Isolation Forest
│   ├── visuals.py                  # Interactive Plotly charts
│   └── security.py                 # Identifier/protected-column detection & safe logging
└── tests/
    ├── __init__.py
    ├── test_data_loader.py
    ├── test_column_mapper.py
    ├── test_modeling.py
    ├── test_preprocessing.py
    └── test_app_integration.py
```

---

## Installation & Running Locally (Windows PowerShell)

1. Navigate to the project root:
   ```powershell
   cd "C:\Users\Muskan\.gemini\antigravity\scratch\BankShield"
   ```

2. Create and activate a virtual environment (optional if `.venv` already exists):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Run the Streamlit application:
   ```powershell
   streamlit run app.py
   ```

5. Run the automated test suite:
   ```powershell
   pytest -v
   ```

---

## Supported File Types & Multi-Worksheet Excel Handling

- **CSV** (`.csv`): Automatically handles UTF-8, UTF-8-SIG, CP1252, and Latin-1 encodings.
- **Excel OpenXML** (`.xlsx`): Uses `openpyxl`.
- **Legacy Excel** (`.xls`): Uses `xlrd`.

When an Excel workbook contains multiple worksheets:
1. All worksheet names are detected and displayed.
2. The user selects **one** worksheet at a time (worksheets are never merged automatically).
3. Switching worksheets or uploading a new file automatically clears previous column mappings and model results to prevent stale outputs.

---

## Expected Target Variables

- **Fraud Detection:** `is_fraud` (supports aliases like `fraud_flag`, `fraud_label`; normalizes `0/1`, `Yes/No`, `True/False`, `Fraud/Legitimate`).
- **Credit Default Prediction:** `loan_default` (supports aliases like `default_flag`, `default_label`; normalizes `0/1`, `Yes/No`, `True/False`, `Default/Paid`).

Both supervised modules operate **independently**: datasets containing only `is_fraud`, only `loan_default`, both targets, or neither target are all handled cleanly.

---

## Sample Datasets (Clearly Synthetic)

- `data/sample_banking_data.csv`: **1,500 synthetic records** (18 columns including `transaction_id`, `customer_id`, `account_id`, `transaction_date`, `transaction_amount`, `transaction_type`, `merchant_category`, `account_age_days`, `customer_age`, `annual_income`, `account_balance`, `credit_score`, `loan_amount`, `debt_to_income_ratio`, `employment_status`, `is_fraud`, `loan_default`, and `dataset_origin`), with realistic missing values and 8 duplicate rows for quality testing.
- `data/sample_banking_workbook.xlsx`: Multi-worksheet synthetic workbook with four sheets:
  - `Combined_Banking_Sample` (both targets)
  - `Transactions_Fraud` (alias column names + `fraud_flag` only)
  - `Loan_Portfolios` (alias column names + `default_label` only)
  - `Unlabelled_Screening` (no supervised targets, ideal for Anomaly Detection)

---

## Models & Evaluation Metrics

### Supervised Classifiers
1. **Logistic Regression** (standardized linear log-odds baseline with inspectable coefficients)
2. **Decision Tree** (interpretable non-linear rule splits)
3. **Random Forest** (ensemble of decision trees for higher stability)

### Evaluation Metrics
- **Accuracy**, **Precision**, **Recall**, **F1 Score**
- **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve)
- **PR-AUC** (Average Precision / Area Under the Precision-Recall Curve — especially informative on imbalanced fraud/default data)
- **Confusion Matrix** explicitly displaying True Positives, True Negatives, False Positives, and False Negatives

### Unsupervised Screening
- **Isolation Forest** (`contamination` configurable from `0.01` to `0.20`), outputting an `anomaly_flag` and relative `anomaly_score` for exploratory review.

---

## Limitations & Responsible Use

- Educational prototype only; not calibrated or validated for live credit underwriting or automated fraud blocking.
- Feature importance and regression coefficients demonstrate statistical association, **not** causality.
- Unsupervised anomaly scores are **not** fraud probabilities and do **not** confirm fraudulent activity.
- Does not implement enterprise authentication, encryption at rest, secure disk erasure, or regulatory compliance controls (GDPR/PCI-DSS/ECOA).
- Identifiers (`transaction_id`, `customer_id`, `account_id`, emails, etc.) and protected characteristics (`gender`, `religion`, `caste`, `race`, `ethnicity`, etc.) are excluded from predictors by default.

---

## Deploying on Streamlit Community Cloud

1. Push the `BankShield/` repository to GitHub (ensure `.venv/` and `__pycache__/` are excluded via `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set the main file path to **`app.py`**.
4. Streamlit Community Cloud will install packages from `requirements.txt` and apply `.streamlit/config.toml` automatically.
5. Click **Deploy**.
