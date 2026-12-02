# FinSmart AI — Personal Expense Tracker with OCR & Machine Learning
### VTU CSE Mini Project — Phase 1 Demonstration (50% Milestone)

[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat&logo=streamlit)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/Database-SQLite3-003B57?style=flat&logo=sqlite)](https://www.sqlite.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=flat&logo=scikit-learn)](https://scikit-learn.org/)
[![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-4B8BBE?style=flat)](https://github.com/JaidedAI/EasyOCR)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly-3F4F75?style=flat&logo=plotly)](https://plotly.com/)

---

## 📌 Executive Summary for VTU Project Evaluators

**FinSmart AI** is an intelligent, automated personal finance assistant developed by four CSE undergraduate students. 

This working version represents the **50% Project Progress Milestone** required for demonstration on **Monday, November 23**. It demonstrates an authentic, working end-to-end pipeline:
1. **Interactive Multi-Page Streamlit Web Interface** with responsive analytics.
2. **Persistent Relational Database (SQLite)** storing transactions with full CRUD capabilities.
3. **Real Optical Character Recognition (EasyOCR)** extracting line-by-line text from uploaded receipt images without hardcoded mocks.
4. **Editable Human-in-the-Loop Review**: Extracted amounts, dates, descriptions, and categories are presented in an editable form for user verification before persisting to SQLite.
5. **Supervised Machine Learning (Multinomial Naive Bayes)** trained on a labeled expense corpus to predict categories from expense descriptions with live probability distributions.
6. **Interactive Visual Analytics (Plotly)** displaying category spending breakdowns and daily expenditure trends.

---

## 🎯 50% Milestone Checklist (Status Report)

| Required Component | Status | Implementation Details |
| :--- | :---: | :--- |
| **Streamlit Dashboard** | **DONE** | Multi-page navigation (Dashboard, Add, OCR, History, ML Inspector) |
| **SQLite Database** | **DONE** | `expenses` table schema, CRUD operations, summary stats in `database.py` |
| **Manual Expense Entry** | **DONE** | Form with amount, date, description, and AI category recommendation |
| **Real Receipt OCR** | **DONE** | EasyOCR text detection + contextual regex parser for amount, date, vendor |
| **Editable OCR Fields** | **DONE** | User can verify/modify extracted details before saving to database |
| **Naive Bayes Classifier** | **DONE** | `TfidfVectorizer` + `MultinomialNB` with live probability breakdown |
| **Plotly Visualizations** | **DONE** | Interactive Donut Chart (Category Share) + Bar Chart (Daily Spending) |
| **Unit & Integration Tests** | **DONE** | 100% passing automated test suite in `test_app.py` |
| **Prophet / LLM Integration**| *Phase 2* | Intentionally deferred to Phase 2 (post-50% review) |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    UI[Streamlit Web Application] --> NAV{Navigation Router}

    NAV -->|Page 1| DASH[Dashboard & Plotly Analytics]
    NAV -->|Page 2| MANUAL[Manual Expense Entry]
    NAV -->|Page 3| OCR[Receipt OCR Scanner]
    NAV -->|Page 4| HIST[Transaction History & CSV Export]
    NAV -->|Page 5| MLPAGE[ML Classifier Inspector]

    MANUAL -->|Predicts Category| ML[Naive Bayes Classifier]
    OCR -->|Image Upload| EASYOCR[EasyOCR Engine]
    EASYOCR -->|Raw Text Lines| PARSER[Regex Amount/Date Parser]
    PARSER -->|Vendor Description| ML
    PARSER -->|Pre-fills| EDITFORM[Editable Review Form]
    
    EDITFORM -->|Confirm & Save| DB[(SQLite Database: finsmart.db)]
    MANUAL -->|Submit| DB
    DB -->|Queries Data| DASH
    DB -->|Filters/Export| HIST
```

---

## 📂 Project Directory Structure

```text
finsmart-ai/
│
├── app.py                   # Main Streamlit web application & page routing
├── database.py              # SQLite schema, connection, and CRUD functions
├── sample_data.py           # Seed transactions & Naive Bayes training corpus
├── ml_classifier.py         # TF-IDF + Multinomial Naive Bayes model
├── ocr_processor.py         # EasyOCR integration & regex receipt parser
├── test_app.py              # Automated test suite (DB, ML, OCR)
├── create_sample_receipt.py # Utility script to generate demo receipt image
├── sample_receipt.png       # Ready-to-use sample receipt for live demo
├── requirements.txt         # Pinned project dependencies
├── README.md                # Project documentation & presentation guide
│
├── models/
│   └── easyocr/             # Cached offline EasyOCR model weights
│
└── .venv/                   # Python virtual environment
```

---

## 🚀 Setup and Run Instructions

### 1. Prerequisites
- **Operating System:** Windows 10 / 11, macOS, or Linux
- **Python:** Python 3.10 to 3.13 installed

### 2. Activate the Virtual Environment
Open PowerShell or Command Prompt in the project folder:
```powershell
cd C:\Users\Lenovo\.gemini\antigravity\scratch\finsmart-ai
.\.venv\Scripts\Activate.ps1
```

*(If using standard Command Prompt `cmd.exe`, run: `.\.venv\Scripts\activate.bat`)*

### 3. Install Dependencies (If setting up fresh)
```bash
pip install -r requirements.txt
```

### 4. Run the Automated Test Suite
Verify that the database, machine learning model, and OCR engine are functioning properly:
```powershell
python -m unittest test_app.py
```
*Expected output:* `Ran 3 tests in ...s - OK`

### 5. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
Streamlit will automatically launch in your default web browser at `http://localhost:8501`.

---

## 🎬 How to Conduct the 50% Milestone Demo

Follow this step-by-step walkthrough during the VTU evaluation:

### Step 1: 📊 Dashboard & Analytics
- Show the KPI cards: Total Spending, Total Transactions, Average Transaction, Top Category.
- Point out the **Category Spending Breakdown** (Plotly donut chart) and **Daily Spending Trend** (Plotly bar chart).
- Explain that all visualizations query the live SQLite database in real time.

### Step 2: ➕ Manual Expense Entry & AI Recommendation
- Enter an expense description like `Swiggy chicken biryani order` or `Uber cab to railway station`.
- Highlight how the Naive Bayes model automatically recommends the category (`Food & Dining` or `Transportation`) with confidence score.
- Click **Save Expense to Database** and show the confirmation banner.

### Step 3: 📸 Receipt OCR Scanner (Live Real-World Test)
- Click the **Receipt OCR Scanner** tab.
- Click **Browse files** and upload `sample_receipt.png` (provided in the folder) or any restaurant/retail receipt.
- Watch EasyOCR extract lines of text and parse:
  - **Amount:** `₹597.50`
  - **Date:** `2026-11-21`
  - **Merchant:** `UDUPI DELIGHT RESTAURANT`
  - **Suggested Category:** `Food & Dining`
- **Crucial Feature to Highlight to Evaluators:** Show that all extracted fields are in editable input boxes. Modify an amount or category if desired, then click **Confirm & Save Extracted Expense to Database**.
- Expand the accordion **"Inspect Authentic Raw OCR Text Lines"** to show real bounding box text extractions.

### Step 4: 📑 Transaction History
- Show that both manual and OCR transactions appear in the table.
- Demonstrate filtering by category (e.g. `Food & Dining`) or source (`ocr`).
- Demonstrate the **Export to CSV** button.

### Step 5: 🧠 ML Category Classifier Inspector
- Demonstrate the underlying **Multinomial Naive Bayes** classifier.
- Type any custom expense description and observe the real-time horizontal probability distribution across all 8 categories.
- Explain the mathematical formulation of Bayes' Theorem and TF-IDF vectorization.

---

## 🎓 VTU CSE Viva & Technical Q&A Guide

### Q1: Why did you choose SQLite over MySQL or MongoDB?
> **Answer:** SQLite is an embedded, serverless, zero-configuration SQL database engine. For a personal finance tracker, it keeps all transaction records in a single local portable file (`finsmart.db`), ensuring privacy, instant query execution, and zero external database server setup overhead.

### Q2: Why use Multinomial Naive Bayes for expense categorization?
> **Answer:** Naive Bayes is an optimal, lightweight algorithm for short text classification. Expense descriptions typically consist of 2 to 6 keywords (e.g., "Uber ride", "Apollo Pharmacy"). Using TF-IDF vectorization with unigrams and bigrams, Multinomial Naive Bayes applies Bayes' Theorem:
> $$P(Category | Words) \propto P(Category) \prod_{i=1}^{n} P(Word_i | Category)$$
> It operates with near-instant inference time (<5ms), requires minimal RAM, and uses Laplace smoothing ($\alpha=0.5$) to gracefully handle unseen words.

### Q3: How does the OCR pipeline work?
> **Answer:** We employ **EasyOCR**, an open-source deep learning OCR framework based on PyTorch, utilizing a CRAFT (Character Region Awareness for Text Detection) network for text localization and a ResNet-LSTM-CTC network for text recognition. Once text lines are detected, our contextual regex parser searches for total amount indicators and date formats, and passes the merchant name to our Naive Bayes model.

### Q4: Why make receipt details editable before saving?
> **Answer:** Real-world receipts often have wrinkles, faint ink, or thermal paper degradation. In safety-critical personal finance software, a "human-in-the-loop" design pattern ensures that AI automates 90% of the manual data entry while the user retains full authority to correct any OCR misreads before persisting to the database.

### Q5: What is the plan for the remaining 50% (Phase 2)?
> **Answer:** 
> 1. **Time-Series Expense Forecasting:** Implementing Facebook Prophet / ARIMA to forecast monthly budget overruns based on historical spending velocity.
> 2. **AI Financial Advisor:** Integrating a localized LLM to provide natural language financial insights and savings recommendations.
> 3. **Budget Alert Thresholds:** Automated warnings when a category exceeds 80% of its monthly allocated budget.

---

## 👥 Student Team Information
- **Institution:** Visvesvaraya Technological University (VTU)
- **Department:** Computer Science & Engineering (CSE)
- **Project Title:** FinSmart AI: Intelligent Personal Expense Manager
- **Milestone:** Phase 1 Progress Demonstration (50% Milestone)
