"""
database.py - SQLite Database Management for FinSmart AI
Handles connection, table creation, insertion, retrieval, and analytics queries.
Designed for VTU CSE Mini Project - clean, modular, and beginner-friendly.
"""

import sqlite3
import os
from datetime import datetime
import pandas as pd

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "finsmart.db")


def get_connection():
    """Create a database connection to the SQLite database."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the expenses and budgets tables if they don't already exist and migrate schema."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expense_date TEXT NOT NULL,
            amount REAL NOT NULL,
            category TEXT NOT NULL,
            description TEXT NOT NULL,
            source TEXT DEFAULT 'manual',
            currency TEXT DEFAULT 'INR',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Schema Migration: Ensure 'currency' column exists in existing databases
    cursor.execute("PRAGMA table_info(expenses)")
    existing_cols = [row["name"] for row in cursor.fetchall()]
    if "currency" not in existing_cols:
        cursor.execute("ALTER TABLE expenses ADD COLUMN currency TEXT DEFAULT 'INR'")

    # Optional budgets table for per-category / per-currency monthly limits
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'INR',
            monthly_limit REAL NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(category, currency)
        )
    """)
    conn.commit()
    conn.close()


def add_expense(
    expense_date: str,
    amount: float,
    category: str,
    description: str,
    source: str = "manual",
    currency: str = "INR"
) -> int:
    """
    Insert a new expense record into SQLite database.
    Validates amount > 0 and non-empty description.
    Preserves currency isolation (defaults to INR).
    Returns the newly inserted row ID.
    """
    init_db()
    clean_amt = float(amount)
    if clean_amt <= 0:
        raise ValueError("Expense amount must be strictly greater than 0.")
    
    clean_desc = description.strip()
    if not clean_desc:
        raise ValueError("Expense description cannot be empty.")

    clean_cat = category.strip() if category else "Other"
    clean_curr = currency.strip().upper() if currency and currency.strip() else "INR"

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO expenses (expense_date, amount, category, description, source, currency)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (str(expense_date), clean_amt, clean_cat, clean_desc, source, clean_curr))
    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id


def get_all_expenses(currency: str = None) -> pd.DataFrame:
    """
    Retrieve expenses ordered by date descending as a pandas DataFrame.
    If currency is provided, filters strictly for that currency code.
    """
    init_db()
    conn = get_connection()
    if currency:
        query = """
            SELECT id, expense_date, amount, category, description, source, currency, created_at
            FROM expenses
            WHERE currency = ?
            ORDER BY expense_date DESC, id DESC
        """
        df = pd.read_sql_query(query, conn, params=(currency.strip().upper(),))
    else:
        query = """
            SELECT id, expense_date, amount, category, description, source, currency, created_at
            FROM expenses
            ORDER BY expense_date DESC, id DESC
        """
        df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_available_currencies() -> list[str]:
    """Retrieve distinct currency codes present in the database, with INR prioritized."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT currency FROM expenses WHERE currency IS NOT NULL AND currency != ''")
    currencies = [row[0].upper() for row in cursor.fetchall()]
    conn.close()
    if "INR" not in currencies:
        currencies.insert(0, "INR")
    else:
        currencies.remove("INR")
        currencies.insert(0, "INR")
    return currencies


def delete_expense(expense_id: int) -> bool:
    """Delete an expense record by its ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
    rows_affected = cursor.rowcount
    conn.commit()
    conn.close()
    return rows_affected > 0


def get_expense_stats(currency: str = "INR"):
    """
    Compute summary statistics for the dashboard for a specific currency.
    Ensures expenses in different currencies are never incorrectly added together.
    """
    clean_curr = currency.strip().upper() if currency and currency.strip() else "INR"
    df = get_all_expenses(currency=clean_curr)
    if df.empty:
        return {
            "total_spending": 0.0,
            "transaction_count": 0,
            "average_expense": 0.0,
            "top_category": "N/A",
            "top_category_amount": 0.0,
            "currency": clean_curr
        }

    total_spending = float(df["amount"].sum())
    transaction_count = len(df)
    avg_expense = float(df["amount"].mean())

    category_summary = df.groupby("category")["amount"].sum()
    if not category_summary.empty:
        top_cat = category_summary.idxmax()
        top_cat_amt = float(category_summary.max())
    else:
        top_cat = "N/A"
        top_cat_amt = 0.0

    return {
        "total_spending": total_spending,
        "transaction_count": transaction_count,
        "average_expense": avg_expense,
        "top_category": top_cat,
        "top_category_amount": top_cat_amt,
        "currency": clean_curr
    }


def seed_initial_data(seed_list):
    """Seed sample transactions if the database is currently empty."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM expenses")
    count = cursor.fetchone()[0]
    
    if count == 0:
        prepared = []
        for row in seed_list:
            if len(row) == 5:
                prepared.append((*row, "INR"))
            else:
                prepared.append(row)
        cursor.executemany("""
            INSERT INTO expenses (expense_date, amount, category, description, source, currency)
            VALUES (?, ?, ?, ?, ?, ?)
        """, prepared)
        conn.commit()
        print(f"Database seeded with {len(prepared)} sample transactions.")
    conn.close()


def set_budget(category: str, monthly_limit: float, currency: str = "INR") -> int:
    """
    Create or update a monthly budget limit for a specific category and currency.
    Validates non-empty category and monthly_limit > 0.
    Returns the budget row ID.
    """
    init_db()
    clean_cat = category.strip() if category else ""
    if not clean_cat:
        raise ValueError("Budget category cannot be empty.")

    clean_limit = float(monthly_limit)
    if clean_limit <= 0:
        raise ValueError("Monthly budget limit must be strictly greater than 0.")

    clean_curr = currency.strip().upper() if currency and currency.strip() else "INR"

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO budgets (category, currency, monthly_limit, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(category, currency) DO UPDATE SET
            monthly_limit = excluded.monthly_limit,
            updated_at = CURRENT_TIMESTAMP
    """, (clean_cat, clean_curr, clean_limit))
    cursor.execute(
        "SELECT id FROM budgets WHERE category = ? AND currency = ?",
        (clean_cat, clean_curr),
    )
    row = cursor.fetchone()
    budget_id = int(row["id"]) if row else cursor.lastrowid
    conn.commit()
    conn.close()
    return budget_id


def get_budgets(currency: str = "INR") -> pd.DataFrame:
    """
    Retrieve stored monthly budgets as a pandas DataFrame.
    When currency is provided, strictly filters by that currency code.
    """
    init_db()
    conn = get_connection()
    if currency:
        clean_curr = currency.strip().upper()
        query = """
            SELECT id, category, currency, monthly_limit, updated_at
            FROM budgets
            WHERE currency = ?
            ORDER BY category ASC
        """
        df = pd.read_sql_query(query, conn, params=(clean_curr,))
    else:
        query = """
            SELECT id, category, currency, monthly_limit, updated_at
            FROM budgets
            ORDER BY currency ASC, category ASC
        """
        df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def delete_budget(category: str, currency: str = "INR") -> bool:
    """Delete a stored monthly budget for a given category and currency."""
    init_db()
    clean_cat = category.strip() if category else ""
    clean_curr = currency.strip().upper() if currency and currency.strip() else "INR"
    if not clean_cat:
        return False

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM budgets WHERE category = ? AND currency = ?",
        (clean_cat, clean_curr),
    )
    rows_affected = cursor.rowcount
    conn.commit()
    conn.close()
    return rows_affected > 0
