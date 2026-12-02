# FinSmart AI
### Intelligent Personal Finance Assistant with OCR, Machine Learning & Predictive Analytics

FinSmart AI is an intelligent personal finance management application designed to simplify expense tracking, automate receipt processing, classify transactions using machine learning, and provide insights into spending patterns through predictive analytics.

Built as an undergraduate Computer Science and Engineering project, the application combines Optical Character Recognition (OCR), supervised machine learning, time-series forecasting, interactive visualizations, and database management in a unified web interface.

---

## Overview

Managing personal finances manually can be time-consuming and makes it difficult to identify spending patterns or anticipate future expenses.

FinSmart AI addresses these challenges by providing an automated platform that allows users to record expenses, extract transaction information from receipts, categorize spending, visualize financial activity, and forecast future expenditure.

## Key Features

### 1. Interactive Financial Dashboard
- Displays total expenditure and transaction statistics.
- Provides category-wise spending breakdowns.
- Visualizes daily spending trends.
- Presents financial information through interactive charts.

### 2. Manual Expense Management
- Add transactions with descriptions, amounts, dates, and categories.
- Receive machine-learning-based category recommendations.
- Store and manage transaction records using SQLite.

### 3. OCR-Based Receipt Scanning
- Upload receipt images for automatic text extraction.
- Uses EasyOCR to recognize text from receipts.
- Extracts relevant information such as merchant names, dates, and amounts.
- Provides editable fields for reviewing extracted information.
- Allows users to verify and correct details before saving transactions.

### 4. Machine Learning Expense Classification
- Uses TF-IDF for text feature extraction.
- Implements the Multinomial Naive Bayes classification algorithm.
- Predicts expense categories from transaction descriptions.
- Provides category probability distributions through an ML inspection interface.

### 5. Predictive Expense Analytics
- Uses Facebook Prophet for time-series forecasting.
- Analyses historical expenditure patterns.
- Estimates future spending trends.
- Helps users understand potential future budget requirements.

### 6. Transaction History & Data Export
- Displays recorded transactions.
- Supports transaction filtering.
- Provides CSV export functionality.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend & Web Framework | Streamlit |
| Database | SQLite |
| OCR Engine | EasyOCR |
| Machine Learning | Scikit-learn |
| Text Feature Extraction | TF-IDF |
| Classification Algorithm | Multinomial Naive Bayes |
| Predictive Analytics | Facebook Prophet |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| Testing | Python Unittest |

---

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Web Application]

    B --> C[Expense Management]
    B --> D[Receipt OCR]
    B --> E[Dashboard & Analytics]
    B --> F[Transaction History]
    B --> G[ML Classifier]
    B --> H[Expense Forecasting]

    C --> I[Naive Bayes Classifier]
    D --> J[EasyOCR Engine]
    J --> K[Receipt Information Parser]
    K --> L[Editable Review Form]

    L --> M[(SQLite Database)]
    C --> M

    M --> E
    M --> F
    M --> H
    M --> G
```

---

## Project Structure

```text
FinSmart-AI/
│
├── app.py
├── database.py
├── ocr_processor.py
├── ml_classifier.py
├── forecaster.py
├── sample_data.py
│
├── test_app.py
├── test_forecaster.py
│
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    └── easyocr/
```

*The project may also contain supporting assets and testing utilities.*

---

## Installation & Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- Internet connection for installing dependencies and downloading OCR models when required.

### 1. Clone the repository

```bash
git clone https://github.com/alfansosheron/FinSmart_AI.git
```

### 2. Navigate to the project directory

```bash
cd FinSmart_AI
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.\.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will be available locally at:

`http://localhost:8501`

---

## Machine Learning Methodology

### Expense Classification

FinSmart AI uses the Multinomial Naive Bayes algorithm to classify transaction descriptions into relevant expense categories.

The classification pipeline consists of:

1. Collecting labelled expense descriptions.
2. Converting text into numerical features using TF-IDF.
3. Training the Multinomial Naive Bayes classifier.
4. Predicting categories for new transaction descriptions.
5. Displaying classification probabilities.

### Receipt Information Extraction

The receipt processing pipeline uses EasyOCR to detect and recognize text from uploaded receipt images.

The extracted text is processed using contextual parsing techniques to identify relevant transaction information. Users can review and edit the extracted information before saving it.

### Expense Forecasting

Facebook Prophet is used to analyse historical expenditure data and generate time-series spending forecasts.

This provides an estimate of future expenditure based on observed historical patterns.

---

## Testing

The project includes automated tests for important application components.

Run the application test suite:

```bash
python -m unittest test_app.py
```

Run forecasting tests:

```bash
python -m unittest test_forecaster.py
```

Testing covers relevant database operations, machine learning functionality, OCR processing, and forecasting components.

---

## Future Enhancements

Potential future improvements include:

- LLM-powered AI Financial Coach for conversational financial assistance.
- Personalized savings recommendations.
- Intelligent spending insights and anomaly detection.
- Monthly budget allocation and threshold alerts.
- Improved financial reporting and analytics.

---

## Project Information

**Project:** FinSmart AI  
**Domain:** Artificial Intelligence & Personal Finance Management  
**Department:** Computer Science & Engineering  
**Institution:** Visvesvaraya Technological University (VTU)  
**Project Type:** Undergraduate Mini Project

---

## Acknowledgements

We acknowledge the open-source communities and developers behind the technologies used in this project, particularly Python, Streamlit, EasyOCR, Scikit-learn, Facebook Prophet, SQLite, and Plotly.

---

*FinSmart AI — Making personal finance management smarter through automation and intelligent analytics.*