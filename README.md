# FinSmart AI — An Intelligent Personal Finance Assistant

[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat&logo=streamlit)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/Database-SQLite3-003B57?style=flat&logo=sqlite)](https://www.sqlite.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=flat&logo=scikit-learn)](https://scikit-learn.org/)
[![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-4B8BBE?style=flat)](https://github.com/JaidedAI/EasyOCR)
[![Prophet](https://img.shields.io/badge/Forecasting-Prophet-008080?style=flat)](https://facebook.github.io/prophet/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly-3F4F75?style=flat&logo=plotly)](https://plotly.com/)

**FinSmart AI** is an offline-capable personal finance web application built with **Python, Streamlit, SQLite, EasyOCR, Scikit-learn, Prophet, Pandas, and Plotly**. It combines real receipt scanning, machine learning expense categorization, time-series month-end forecasting, multi-currency analytics, and a grounded offline AI Financial Coach.

---

## Core Features (7 Application Pages)

1. **Dashboard & Analytics (`app.py`)**
   - Strictly currency-isolated KPI metrics (`Total Spending`, `Transactions`, `Average Transaction`, `Top Category`) for `INR`, `USD`, `EUR`, and `GBP`.
   - Interactive Plotly visualizations (category breakdown chart and daily spending trend) built directly from live SQLite queries.

2. **Add Expense (Manual)**
   - Enter amount, currency, date, and description with live AI category recommendations.
   - Preserves explicit user category overrides and warns on low-confidence predictions rather than pretending certainty.

3. **Receipt OCR Scanner (`ocr_processor.py`)**
   - Uses **EasyOCR** (`detail=1`) with OpenCV/PIL preprocessing (EXIF orientation correction, size normalization, Hough-line deskewing, conditional CLAHE contrast recovery, mild unsharp masking).
   - Tilt-aware spatial row reconstruction for multi-column bills, currency detection (`INR`, `USD`, `EUR`, `GBP`), watermark/address/GST filtering, final total isolation (`GRAND TOTAL`, `NET PAYABLE`, `BILL AMOUNT`, `AMOUNT PAID`, split totals, comma formatting), transaction vs. print-date prioritization, and itemized line extraction.
   - Human-in-the-loop editable review form with missing/ambiguous field warnings and duplicate-save protection before database insertion.

4. **Transaction History**
   - Search and filter stored transactions by category, currency, and entry source (`manual` vs. `ocr`), delete individual rows, and export records to CSV.

5. **ML Category Classifier (`ml_classifier.py`, `sample_data.py`)**
   - Word `(1, 2)`-gram + character `char_wb` `(3, 5)`-gram `FeatureUnion` TF-IDF vectorization paired with `MultinomialNB(alpha=0.5)` across 8 fixed categories (`200` balanced training descriptions, `25` per category) with SHA-256 corpus-hash cache invalidation and low-confidence review thresholds (`< 0.30`).

6. **Month-End Spending Prediction (`forecaster.py`)**
   - Currency-isolated daily aggregation with explicit zero-spending day fill (`0.0`), one-time exceptional expense isolation (without modifying database records), constrained Prophet trend fitting (`flat` on short spans, damped linear on longer spans), non-negative predictions, simple daily-mean baseline comparisons, reliability ratings (`high` / `moderate` / `low`), and out-of-sample holdout backtesting.

7. **AI Financial Coach (`financial_coach.py`)**
   - Clean, chat-first personal finance assistant powered by an offline deterministic reasoning engine grounded in live SQLite records, category budgets (`budgets` table with 80%/100% alerts), outlier-vs-everyday analysis, and Prophet trend forecasts (optional opt-in LLM hook without requiring paid APIs).

---

## Project Structure

```text
finsmart-ai-share/
├── app.py                     # Main Streamlit application & 7-page navigation
├── database.py                # SQLite schema (expenses & budgets) and CRUD queries
├── sample_data.py             # 8 categories, seed expenses & 200-sample ML corpus
├── ml_classifier.py           # Word + char TF-IDF & MultinomialNB expense classifier
├── ocr_processor.py           # Preprocessing, EasyOCR spatial reconstruction & parser
├── forecaster.py              # Zero-filled, outlier-aware Prophet forecaster & backtester
├── financial_coach.py         # Grounded offline AI Financial Coach & budget alerts
├── create_sample_receipt.py   # Utility to generate demo sample_receipt.png
├── sample_receipt.png         # Demo INR restaurant receipt image
├── requirements.txt           # Python package requirements
├── start_finsmart.bat         # Windows launcher script
├── .gitignore                 # Excludes DB files, cached models, venvs & secrets
├── test_app.py                # DB, ML, OCR, Dashboard & History unit/integration suite
├── test_ml_classifier.py      # 64-item zero-overlap held-out ML evaluation suite
├── test_ocr_evaluation.py     # 10-receipt OCR benchmark & edge-case regression suite
├── test_forecaster.py         # Forecasting edge-case & holdout backtesting suite
└── test_coach.py              # Budget threshold, isolation & Coach QA test suite
```

---

## Installation & Setup

### Prerequisites
- **Python:** 3.10 – 3.13
- **OS:** Windows 10/11, macOS, or Linux

### Local Setup
```powershell
cd C:\Users\Lenovo\OneDrive\Desktop\finsmart-ai-share
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the Application
```powershell
streamlit run app.py
```
Or double-click `start_finsmart.bat` on Windows (automatically detects `.venv` in the project or configured scratch environment and starts `app.py` at `http://localhost:8501`).

---

## Automated Tests

All 52 tests across the 5 test modules use isolated temporary databases so `finsmart.db` is never modified:

```powershell
python -m unittest test_ml_classifier test_ocr_evaluation test_app test_forecaster test_coach -v
```

Latest verified test & benchmark summary:
- **Total automated tests:** `52/52` passed (`OK`)
- **ML Classifier (`test_ml_classifier.py`):** `63/64 (98.4%)` held-out accuracy across 8 categories (zero overlap with training corpus)
- **Receipt OCR Benchmark (`test_ocr_evaluation.py`):** `10/10` Merchant, `10/10` Date, `10/10` Final Total, `8/10` strict line-item receipt match (`24/27 = 88.9%` item recall) on `sample_receipt.png` plus 9 rendered real-world test conditions
- **Forecaster Backtesting (`test_forecaster.py`):** Verified out-of-sample holdout backtests, empty/1-day/sparse guards, outlier isolation, completed months, and non-negative predictions

---

## Known Limitations
- **Receipt OCR:** Heavy perspective skew (>15°), crumpled/glare-obscured mobile photos, or visually similar digits (e.g. `6` vs. `8`) can still misread characters; the editable review form and confidence alerts remain essential before saving.
- **ML Classifier:** Trained on a curated 200-phrase English dataset; unfamiliar brand names or ambiguous short phrases trigger low-confidence manual-review warnings (`< 30%`).
- **Prophet Forecasting:** Needs at least 5 active spending days with variation. Short or sparse histories with long unlogged gaps receive a explicit `low` reliability rating, and simple daily-mean baselines perform similarly on short (<1.5 month) personal histories.
- **Streamlit Cloud Notes:** Deploying all ML/OCR/Forecasting stacks (`torch`, `easyocr`, `prophet`, `cmdstanpy`) together can exceed Streamlit Community Cloud free-tier RAM (1 GB) and build time limits, and SQLite (`finsmart.db`) uses ephemeral container storage on free cloud hosting. For live demonstrations, running locally is recommended.
