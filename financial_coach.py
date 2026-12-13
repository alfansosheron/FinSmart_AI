"""
financial_coach.py - Grounded AI Financial Coach for FinSmart AI
Provides currency-isolated financial context generation, monthly & category-wise
spending analysis, outlier/lump-sum awareness, completed-month vs MTD comparisons,
Prophet forecast integration with reliability caveats, 80%/100% & unbudgeted
category intelligence, personalized saving recommendations, and a deterministic
offline conversational Q&A engine with optional LLM enhancement.
"""

from __future__ import annotations

import calendar
import json
import os
import urllib.request
from datetime import date
from typing import Callable, Optional

import pandas as pd

import database
from forecaster import forecast_month_end_spending
from sample_data import EXPENSE_CATEGORIES

CURRENCY_SYMBOLS = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
}

DISCRETIONARY_CATEGORIES = {
    "Food & Dining",
    "Entertainment",
    "Shopping",
}

ESSENTIAL_CATEGORIES = {
    "Groceries",
    "Transportation",
    "Utilities & Bills",
    "Healthcare & Medical",
    "Education & Stationery",
}

CATEGORY_SAVING_TIPS = {
    "Food & Dining": "Cooking more meals at home or limiting restaurant/delivery orders to weekends can lower monthly food costs.",
    "Entertainment": "Review recurring streaming subscriptions and pause any services rarely used this month.",
    "Shopping": "Use a 24-hour wait rule before non-essential clothing or online purchases.",
    "Transportation": "Batching errands or using public transit passes instead of single-ride cabs helps trim commute spend.",
    "Groceries": "Planning a weekly grocery list ahead of shopping helps reduce impulse purchases.",
    "Utilities & Bills": "Monitor recurring data/electricity usage and switch off standby appliances to keep utility bills predictable.",
    "Healthcare & Medical": "Check generic medicine options where appropriate and keep preventive checkups scheduled.",
    "Education & Stationery": "Use library resources, shared notes, or digital materials for routine study expenses (tuition/exam fees are typically fixed).",
}


def format_currency(amount: float, currency: str = "INR") -> str:
    """Format an amount using the symbol for a single isolated currency."""
    clean_curr = (currency or "INR").strip().upper()
    sym = CURRENCY_SYMBOLS.get(clean_curr, f"{clean_curr} ")
    return f"{sym}{float(amount):,.2f}"


def _get_month_and_prev_bounds(ref_date: Optional[date] = None) -> dict:
    """Return calendar bounds for the reference month and its preceding month."""
    current = ref_date or date.today()
    month_start = current.replace(day=1)
    days_in_month = calendar.monthrange(current.year, current.month)[1]
    month_end = current.replace(day=days_in_month)

    if current.month == 1:
        prev_year, prev_month = current.year - 1, 12
    else:
        prev_year, prev_month = current.year, current.month - 1

    prev_start = date(prev_year, prev_month, 1)
    prev_days = calendar.monthrange(prev_year, prev_month)[1]
    prev_end = date(prev_year, prev_month, prev_days)
    prev_same_day = min(current.day, prev_days)
    prev_same_period_end = date(prev_year, prev_month, prev_same_day)

    return {
        "ref_date": current,
        "month_start": month_start,
        "month_end": month_end,
        "days_in_month": days_in_month,
        "days_elapsed": current.day,
        "days_remaining": max(0, days_in_month - current.day),
        "is_month_complete": current == month_end,
        "prev_start": prev_start,
        "prev_end": prev_end,
        "prev_same_period_end": prev_same_period_end,
    }


def _compute_category_breakdown(df: pd.DataFrame) -> list[dict]:
    """Compute sorted category spending totals and percentage shares."""
    if df.empty:
        return []

    total = float(df["amount_num"].sum())
    grouped = (
        df.groupby("category", as_index=False)
        .agg(amount=("amount_num", "sum"), count=("amount_num", "count"))
        .sort_values(by=["amount", "category"], ascending=[False, True])
        .reset_index(drop=True)
    )

    breakdown = []
    for _, row in grouped.iterrows():
        amt = float(row["amount"])
        pct = (amt / total * 100.0) if total > 0 else 0.0
        breakdown.append({
            "category": str(row["category"]),
            "amount": round(amt, 2),
            "percentage": round(pct, 2),
            "count": int(row["count"]),
        })
    return breakdown


def _detect_large_outlier(df: pd.DataFrame, total_amt: float) -> dict:
    """
    Identify if a single large/one-time transaction (such as semester fees) dominates
    the period total so coaching insights separate lump-sum costs from everyday spending.
    """
    if df.empty or len(df) < 2 or total_amt <= 0:
        return {
            "has_large_outlier": False,
            "outlier": None,
            "regular_total": round(total_amt, 2),
            "regular_count": int(len(df)),
        }

    ordered = df.sort_values("amount_num", ascending=False)
    top_row = ordered.iloc[0]
    top_amt = float(top_row["amount_num"])
    rest_df = ordered.iloc[1:]
    rest_median = float(rest_df["amount_num"].median()) if not rest_df.empty else 0.0
    share_pct = (top_amt / total_amt) * 100.0

    is_outlier = (share_pct >= 50.0) and (rest_median <= 0 or top_amt >= 4.0 * rest_median)
    if not is_outlier:
        return {
            "has_large_outlier": False,
            "outlier": None,
            "regular_total": round(total_amt, 2),
            "regular_count": int(len(df)),
        }

    return {
        "has_large_outlier": True,
        "outlier": {
            "date": str(top_row["parsed_date"]),
            "category": str(top_row["category"]),
            "description": str(top_row["description"]),
            "amount": round(top_amt, 2),
            "share_pct": round(share_pct, 2),
        },
        "regular_total": round(max(0.0, total_amt - top_amt), 2),
        "regular_count": int(len(rest_df)),
        "regular_breakdown": _compute_category_breakdown(rest_df),
    }


def analyze_monthly_spending(
    expenses_df: pd.DataFrame,
    currency: str = "INR",
    ref_date: Optional[date] = None,
) -> dict:
    """
    Analyze monthly spending, category distribution, outlier vs everyday spend,
    and previous-month comparison using verified SQLite records for a single currency.
    """
    clean_curr = (currency or "INR").strip().upper()
    bounds = _get_month_and_prev_bounds(ref_date)

    if expenses_df.empty:
        working = pd.DataFrame(columns=["parsed_date", "amount_num", "category", "description"])
    else:
        working = expenses_df.copy()
        working["parsed_date"] = pd.to_datetime(working["expense_date"], errors="coerce").dt.date
        working["amount_num"] = pd.to_numeric(working["amount"], errors="coerce")
        working = working.dropna(subset=["parsed_date", "amount_num"])
        working = working[working["amount_num"] > 0]

    if working.empty:
        return {
            "currency": clean_curr,
            "month_label": bounds["ref_date"].strftime("%B %Y"),
            "prev_month_label": bounds["prev_start"].strftime("%B %Y"),
            "bounds": bounds,
            "has_any_data": False,
            "current_month_total": 0.0,
            "current_month_count": 0,
            "current_month_unique_days": 0,
            "daily_average_mtd": 0.0,
            "pace_projected_month_end": 0.0,
            "prev_month_total": 0.0,
            "prev_month_count": 0,
            "prev_month_same_period_total": 0.0,
            "prev_month_same_period_count": 0,
            "month_change_amount": 0.0,
            "month_change_pct": None,
            "month_trend": "no_data",
            "all_time_total": 0.0,
            "all_time_count": 0,
            "category_breakdown": [],
            "prev_month_category_breakdown": [],
            "all_time_category_breakdown": [],
            "highest_category": None,
            "prev_month_highest_category": None,
            "all_time_highest_category": None,
            "category_deltas": [],
            "top_expenses": [],
            "outlier_info": {"has_large_outlier": False, "outlier": None, "regular_total": 0.0, "regular_count": 0},
            "regular_median": 0.0,
            "regular_mean": 0.0,
            "small_purchases": {"count": 0, "total": 0.0, "threshold": 0.0},
            "top_frequent_category": None,
            "regular_discretionary_total": 0.0,
            "regular_essential_total": 0.0,
            "discretionary_total": 0.0,
            "essential_total": 0.0,
        }

    mtd_mask = (working["parsed_date"] >= bounds["month_start"]) & (
        working["parsed_date"] <= bounds["ref_date"]
    )
    prev_mask = (working["parsed_date"] >= bounds["prev_start"]) & (
        working["parsed_date"] <= bounds["prev_end"]
    )
    prev_same_mask = (working["parsed_date"] >= bounds["prev_start"]) & (
        working["parsed_date"] <= bounds["prev_same_period_end"]
    )

    mtd_df = working.loc[mtd_mask]
    prev_df = working.loc[prev_mask]
    prev_same_df = working.loc[prev_same_mask]

    curr_total = float(mtd_df["amount_num"].sum())
    curr_count = int(len(mtd_df))
    curr_unique_days = int(mtd_df["parsed_date"].nunique()) if not mtd_df.empty else 0

    prev_total = float(prev_df["amount_num"].sum())
    prev_count = int(len(prev_df))
    prev_same_total = float(prev_same_df["amount_num"].sum())
    prev_same_count = int(len(prev_same_df))

    daily_avg_mtd = curr_total / max(1, bounds["days_elapsed"])
    pace_projected = daily_avg_mtd * bounds["days_in_month"]

    change_amt = curr_total - prev_total
    if prev_total > 0:
        change_pct = round((change_amt / prev_total) * 100.0, 2)
        if change_amt > 0.01:
            trend = "higher"
        elif change_amt < -0.01:
            trend = "lower"
        else:
            trend = "equal"
    else:
        change_pct = None
        trend = "no_prior_data"

    curr_cat_breakdown = _compute_category_breakdown(mtd_df)
    prev_cat_breakdown = _compute_category_breakdown(prev_df)
    all_cat_breakdown = _compute_category_breakdown(working)

    curr_map = {item["category"]: item["amount"] for item in curr_cat_breakdown}
    prev_map = {item["category"]: item["amount"] for item in prev_cat_breakdown}
    all_cats = sorted(set(curr_map.keys()) | set(prev_map.keys()))
    category_deltas = []
    for cat in all_cats:
        c_amt = curr_map.get(cat, 0.0)
        p_amt = prev_map.get(cat, 0.0)
        diff = c_amt - p_amt
        pct = round((diff / p_amt) * 100.0, 2) if p_amt > 0 else None
        category_deltas.append({
            "category": cat,
            "current_amount": round(c_amt, 2),
            "previous_amount": round(p_amt, 2),
            "difference": round(diff, 2),
            "change_pct": pct,
        })
    category_deltas.sort(key=lambda x: x["difference"], reverse=True)

    source_for_top = mtd_df if not mtd_df.empty else working
    top_rows = source_for_top.sort_values("amount_num", ascending=False).head(3)
    top_expenses = [
        {
            "date": str(r["parsed_date"]),
            "category": str(r["category"]),
            "description": str(r["description"]),
            "amount": round(float(r["amount_num"]), 2),
        }
        for _, r in top_rows.iterrows()
    ]

    outlier_info = _detect_large_outlier(mtd_df, curr_total) if not mtd_df.empty else {
        "has_large_outlier": False,
        "outlier": None,
        "regular_total": 0.0,
        "regular_count": 0,
    }

    active_df = mtd_df if not mtd_df.empty else working
    # Regular (non-outlier) transaction analytics: small frequent purchases & everyday essential/discretionary split
    regular_df = active_df
    if not mtd_df.empty and outlier_info.get("has_large_outlier"):
        max_idx = mtd_df["amount_num"].idxmax()
        regular_df = mtd_df.drop(index=max_idx)

    if not regular_df.empty:
        reg_median = float(regular_df["amount_num"].median())
        reg_mean = float(regular_df["amount_num"].mean())
        small_cutoff = min(max(reg_median * 1.25, 100.0 if clean_curr == "INR" else 10.0), 500.0 if clean_curr == "INR" else 25.0)
        small_df = regular_df[regular_df["amount_num"] <= small_cutoff]
        small_stats = {
            "count": int(len(small_df)),
            "total": round(float(small_df["amount_num"].sum()), 2),
            "threshold": round(small_cutoff, 2),
        }
        cat_counts = regular_df["category"].value_counts()
        top_freq_cat = {
            "category": str(cat_counts.index[0]),
            "count": int(cat_counts.iloc[0]),
        }
        reg_disc = float(regular_df[regular_df["category"].isin(DISCRETIONARY_CATEGORIES)]["amount_num"].sum())
        reg_ess = float(regular_df[~regular_df["category"].isin(DISCRETIONARY_CATEGORIES)]["amount_num"].sum())
    else:
        reg_median = 0.0
        reg_mean = 0.0
        small_stats = {"count": 0, "total": 0.0, "threshold": 0.0}
        top_freq_cat = None
        reg_disc = 0.0
        reg_ess = 0.0

    disc_total = float(active_df[active_df["category"].isin(DISCRETIONARY_CATEGORIES)]["amount_num"].sum())
    ess_total = float(active_df[~active_df["category"].isin(DISCRETIONARY_CATEGORIES)]["amount_num"].sum())

    return {
        "currency": clean_curr,
        "month_label": bounds["ref_date"].strftime("%B %Y"),
        "prev_month_label": bounds["prev_start"].strftime("%B %Y"),
        "bounds": bounds,
        "has_any_data": True,
        "current_month_total": round(curr_total, 2),
        "current_month_count": curr_count,
        "current_month_unique_days": curr_unique_days,
        "daily_average_mtd": round(daily_avg_mtd, 2),
        "pace_projected_month_end": round(pace_projected, 2),
        "prev_month_total": round(prev_total, 2),
        "prev_month_count": prev_count,
        "prev_month_same_period_total": round(prev_same_total, 2),
        "prev_month_same_period_count": prev_same_count,
        "month_change_amount": round(change_amt, 2),
        "month_change_pct": change_pct,
        "month_trend": trend,
        "all_time_total": round(float(working["amount_num"].sum()), 2),
        "all_time_count": int(len(working)),
        "category_breakdown": curr_cat_breakdown,
        "prev_month_category_breakdown": prev_cat_breakdown,
        "all_time_category_breakdown": all_cat_breakdown,
        "highest_category": curr_cat_breakdown[0] if curr_cat_breakdown else None,
        "prev_month_highest_category": prev_cat_breakdown[0] if prev_cat_breakdown else None,
        "all_time_highest_category": all_cat_breakdown[0] if all_cat_breakdown else None,
        "category_deltas": category_deltas,
        "top_expenses": top_expenses,
        "outlier_info": outlier_info,
        "regular_median": round(reg_median, 2),
        "regular_mean": round(reg_mean, 2),
        "small_purchases": small_stats,
        "top_frequent_category": top_freq_cat,
        "regular_discretionary_total": round(reg_disc, 2),
        "regular_essential_total": round(reg_ess, 2),
        "discretionary_total": round(disc_total, 2),
        "essential_total": round(ess_total, 2),
    }


def _annotate_forecast(forecast_info: dict, spending_analysis: dict) -> dict:
    """
    Add coaching reliability context to forecaster output without altering its values.
    Respects outlier adjustments already applied in forecaster.py.
    """
    annotated = dict(forecast_info)
    if annotated.get("status") != "ok":
        annotated["is_skewed"] = False
        annotated["skew_reason"] = ""
        return annotated

    est = float(annotated.get("estimated_month_end") or 0.0)
    curr_total = spending_analysis["current_month_total"]
    prev_total = spending_analysis["prev_month_total"]
    curr_days = spending_analysis["current_month_unique_days"]
    outlier = spending_analysis.get("outlier_info", {})
    rel_level = annotated.get("reliability_level", "low")

    is_skewed = False
    skew_reason = ""

    # Only mark the primary prediction itself as skewed if it remains explosively inflated
    if curr_days <= 2 and est > max(curr_total, prev_total, 1.0) * 5.0:
        is_skewed = True
        skew_reason = (
            f"only {curr_days} transaction day(s) appear in {spending_analysis['month_label']}, "
            "and recent spikes push the unadjusted trend upward"
        )
    elif rel_level == "low" and outlier.get("has_large_outlier") and est > max(curr_total, 1.0) * 2.5:
        out = outlier["outlier"]
        is_skewed = True
        skew_reason = (
            f"a single {format_currency(out['amount'], spending_analysis['currency'])} "
            f"{out['category']} expense ({out['description']}) on {out['date']} skews the trend"
        )

    annotated["is_skewed"] = is_skewed
    annotated["skew_reason"] = skew_reason
    return annotated


def evaluate_budgets(
    budgets_df: pd.DataFrame,
    category_breakdown: list[dict],
    current_month_total: float,
    currency: str = "INR",
    forecast_info: Optional[dict] = None,
    prev_month_total: float = 0.0,
    prev_month_breakdown: Optional[list[dict]] = None,
) -> dict:
    """
    Evaluate configured monthly budgets and produce 80% warning and 100% exceeded alerts.
    Explicitly distinguishes budgeted categories (within/approaching/exceeded) from
    active categories that have no configured category budget.
    """
    clean_curr = (currency or "INR").strip().upper()
    cat_spent_map = {item["category"].lower(): item["amount"] for item in category_breakdown}

    if budgets_df.empty:
        unbudgeted = [
            {"category": item["category"], "spent": item["amount"]}
            for item in category_breakdown
        ]
        return {
            "has_budgets": False,
            "currency": clean_curr,
            "items": [],
            "within_budget": [],
            "warnings_80": [],
            "exceeded_100": [],
            "projected_exceedances": [],
            "unbudgeted_categories": unbudgeted,
            "prev_month_exceeded": [],
            "total_category_budget": 0.0,
            "overall_budget_limit": None,
            "effective_total_limit": 0.0,
        }

    items = []
    within_budget = []
    warnings_80 = []
    exceeded_100 = []
    projected_exceedances = []
    prev_month_exceeded = []
    budgeted_cat_names_lower = set()
    total_category_budget = 0.0
    overall_budget_limit = None

    est_month_end = None
    if forecast_info and forecast_info.get("status") == "ok" and not forecast_info.get("is_skewed"):
        est_month_end = forecast_info.get("estimated_month_end")

    prev_map = {item["category"].lower(): item["amount"] for item in (prev_month_breakdown or [])}

    for _, row in budgets_df.iterrows():
        cat = str(row["category"]).strip()
        limit_val = float(row["monthly_limit"])
        is_overall = cat.lower() == "overall"

        if is_overall:
            spent = float(current_month_total)
            prev_spent = float(prev_month_total)
            overall_budget_limit = round(limit_val, 2)
        else:
            budgeted_cat_names_lower.add(cat.lower())
            spent = float(cat_spent_map.get(cat.lower(), 0.0))
            prev_spent = float(prev_map.get(cat.lower(), 0.0))
            total_category_budget += limit_val

        util_pct = (spent / limit_val * 100.0) if limit_val > 0 else 0.0
        remaining = limit_val - spent

        if util_pct >= 100.0:
            status = "exceeded_100"
        elif util_pct >= 80.0:
            status = "warning_80"
        else:
            status = "ok"

        projected_over = False
        projected_overrun = 0.0
        if is_overall and est_month_end is not None and est_month_end > limit_val:
            projected_over = True
            projected_overrun = round(est_month_end - limit_val, 2)

        entry = {
            "category": cat,
            "currency": clean_curr,
            "monthly_limit": round(limit_val, 2),
            "spent": round(spent, 2),
            "remaining": round(remaining, 2),
            "utilization_pct": round(util_pct, 2),
            "status": status,
            "projected_over_budget": projected_over,
            "projected_overrun": projected_overrun,
        }
        items.append(entry)

        if status == "exceeded_100":
            exceeded_100.append(entry)
        elif status == "warning_80":
            warnings_80.append(entry)
        else:
            within_budget.append(entry)

        if projected_over:
            projected_exceedances.append(entry)

        if prev_spent >= limit_val and limit_val > 0:
            prev_month_exceeded.append({
                "category": cat,
                "monthly_limit": round(limit_val, 2),
                "prev_spent": round(prev_spent, 2),
                "prev_over_by": round(prev_spent - limit_val, 2),
                "prev_util_pct": round((prev_spent / limit_val) * 100.0, 2),
            })

    unbudgeted_categories = [
        {"category": item["category"], "spent": item["amount"]}
        for item in category_breakdown
        if item["category"].lower() not in budgeted_cat_names_lower
    ]

    effective_total_limit = (
        overall_budget_limit if overall_budget_limit is not None else round(total_category_budget, 2)
    )
    if (
        overall_budget_limit is None
        and total_category_budget > 0
        and est_month_end is not None
        and est_month_end > total_category_budget
    ):
        projected_exceedances.append({
            "category": "Combined Category Budgets",
            "currency": clean_curr,
            "monthly_limit": round(total_category_budget, 2),
            "spent": round(current_month_total, 2),
            "remaining": round(total_category_budget - current_month_total, 2),
            "utilization_pct": round((current_month_total / total_category_budget) * 100.0, 2),
            "status": "exceeded_100" if current_month_total >= total_category_budget else "ok",
            "projected_over_budget": True,
            "projected_overrun": round(est_month_end - total_category_budget, 2),
        })

    return {
        "has_budgets": True,
        "currency": clean_curr,
        "items": items,
        "within_budget": within_budget,
        "warnings_80": warnings_80,
        "exceeded_100": exceeded_100,
        "projected_exceedances": projected_exceedances,
        "unbudgeted_categories": unbudgeted_categories,
        "prev_month_exceeded": prev_month_exceeded,
        "total_category_budget": round(total_category_budget, 2),
        "overall_budget_limit": overall_budget_limit,
        "effective_total_limit": effective_total_limit,
    }


def detect_overspending(spending_analysis: dict, budget_eval: dict, forecast_info: dict) -> dict:
    """
    Detect overspending signals from budgets, Prophet projections, and month-over-month pace.
    Never treats missing current-month data as proof of safe spending.
    """
    curr = spending_analysis["currency"]
    signals = []
    insufficient_current_data = (spending_analysis["current_month_count"] == 0)

    for item in budget_eval.get("exceeded_100", []):
        over_amt = abs(item["remaining"])
        signals.append(
            f"{item['category']} has exceeded its {format_currency(item['monthly_limit'], curr)} budget "
            f"({item['utilization_pct']:.1f}% used, over by {format_currency(over_amt, curr)})."
        )

    for item in budget_eval.get("warnings_80", []):
        signals.append(
            f"{item['category']} is approaching its limit at {item['utilization_pct']:.1f}% "
            f"({format_currency(item['remaining'], curr)} remaining of {format_currency(item['monthly_limit'], curr)})."
        )

    for item in budget_eval.get("projected_exceedances", []):
        if item["status"] != "exceeded_100":
            signals.append(
                f"Prophet estimates {format_currency(forecast_info['estimated_month_end'], curr)} by month-end, "
                f"which could exceed {item['category']} ({format_currency(item['monthly_limit'], curr)}) "
                f"by {format_currency(item['projected_overrun'], curr)}."
            )

    prev_total = spending_analysis["prev_month_total"]
    curr_total = spending_analysis["current_month_total"]
    outlier_info = spending_analysis.get("outlier_info", {})

    if prev_total > 0 and curr_total > prev_total:
        if outlier_info.get("has_large_outlier"):
            out = outlier_info["outlier"]
            signals.append(
                f"{spending_analysis['month_label']} MTD ({format_currency(curr_total, curr)}) exceeds "
                f"completed {spending_analysis['prev_month_label']} ({format_currency(prev_total, curr)}), "
                f"mainly due to a one-time {format_currency(out['amount'], curr)} {out['category']} expense "
                f"(everyday spend is {format_currency(outlier_info['regular_total'], curr)})."
            )
        else:
            signals.append(
                f"{spending_analysis['month_label']} MTD ({format_currency(curr_total, curr)}) already exceeds "
                f"completed {spending_analysis['prev_month_label']} ({format_currency(prev_total, curr)})."
            )
    elif prev_total > 0 and curr_total > 0:
        same_prev = spending_analysis.get("prev_month_same_period_total", 0.0)
        if same_prev > 0 and curr_total >= same_prev * 1.25:
            signals.append(
                f"Spend through day {spending_analysis['bounds']['days_elapsed']} "
                f"({format_currency(curr_total, curr)}) is running ahead of the same period in "
                f"{spending_analysis['prev_month_label']} ({format_currency(same_prev, curr)})."
            )

    # Check discretionary concentration excluding one-time essential fees
    highest = spending_analysis.get("highest_category")
    if (
        highest
        and highest["category"] in DISCRETIONARY_CATEGORIES
        and highest["percentage"] >= 40.0
        and spending_analysis["current_month_count"] >= 2
    ):
        signals.append(
            f"{highest['category']} makes up {highest['percentage']:.1f}% "
            f"({format_currency(highest['amount'], curr)}) of {spending_analysis['month_label']} spending."
        )

    if insufficient_current_data and budget_eval.get("prev_month_exceeded"):
        p_ex = budget_eval["prev_month_exceeded"][0]
        signals.append(
            f"Completed {spending_analysis['prev_month_label']} ({format_currency(p_ex['prev_spent'], curr)}) "
            f"exceeded your {p_ex['category']} budget ({format_currency(p_ex['monthly_limit'], curr)}) "
            f"by {format_currency(p_ex['prev_over_by'], curr)}."
        )

    return {
        "is_overspending": bool(
            budget_eval.get("exceeded_100")
            or budget_eval.get("warnings_80")
            or budget_eval.get("projected_exceedances")
            or (prev_total > 0 and curr_total > prev_total)
        ),
        "has_alerts": len(signals) > 0,
        "insufficient_current_data": insufficient_current_data,
        "signals": signals,
    }


def generate_saving_recommendations(context: dict) -> list[str]:
    """
    Generate practical, data-grounded saving recommendations from real SQLite numbers.
    Separates one-time essential outliers from controllable everyday spending and never invents figures.
    """
    curr = context["currency"]
    analysis = context["spending_analysis"]
    budgets = context["budget_evaluation"]
    forecast = context["forecast"]

    if not analysis["has_any_data"]:
        return [
            f"No {curr} transactions are stored yet. Record manual expenses or scan receipts "
            f"so FinSmart AI can generate personalized saving recommendations."
        ]

    recommendations = []

    # 1. Budget-exceeded or approaching-limit categories
    for item in budgets.get("exceeded_100", []) + budgets.get("warnings_80", []):
        cat = item["category"]
        tip = CATEGORY_SAVING_TIPS.get(cat, "Pause non-essential spending in this category for the rest of the month.")
        if item["status"] == "exceeded_100":
            recommendations.append(
                f"**{cat} (Over Budget — {item['utilization_pct']:.1f}%):** You spent "
                f"{format_currency(item['spent'], curr)} vs your {format_currency(item['monthly_limit'], curr)} limit. {tip}"
            )
        else:
            recommendations.append(
                f"**{cat} (80%+ Warning — {item['utilization_pct']:.1f}%):** "
                f"{format_currency(item['remaining'], curr)} remains in this budget. {tip}"
            )

    # 2. Target controllable/discretionary category (using non-outlier everyday spend if a large fee dominates)
    outlier_info = analysis.get("outlier_info", {})
    if analysis["category_breakdown"] and outlier_info.get("has_large_outlier"):
        breakdown = outlier_info.get("regular_breakdown", [])
        scope_label = f"{analysis['month_label']} everyday spend"
    else:
        breakdown = analysis["category_breakdown"] or analysis["all_time_category_breakdown"]
        scope_label = analysis["month_label"] if analysis["category_breakdown"] else "recorded history"

    disc_items = [c for c in breakdown if c["category"] in DISCRETIONARY_CATEGORIES]
    target_cat = disc_items[0] if disc_items else (breakdown[0] if breakdown else None)

    if target_cat:
        cut_15 = round(target_cat["amount"] * 0.15, 2)
        cat_name = target_cat["category"]
        tip = CATEGORY_SAVING_TIPS.get(cat_name, "Trimming non-essential purchases here offers immediate savings.")
        recommendations.append(
            f"**Trim {cat_name} ({target_cat['percentage']:.1f}% of {scope_label}):** "
            f"Cutting {cat_name} ({format_currency(target_cat['amount'], curr)}) by 15% would save "
            f"{format_currency(cut_15, curr)}. {tip}"
        )

    # 3. Historical discretionary tip if current month has 0 transactions and previous month exceeded budget
    if analysis["current_month_count"] == 0 and budgets.get("prev_month_exceeded"):
        p_ex = budgets["prev_month_exceeded"][0]
        recommendations.append(
            f"**Stay below {format_currency(p_ex['monthly_limit'], curr)} this month:** "
            f"Completed {analysis['prev_month_label']} reached {format_currency(p_ex['prev_spent'], curr)}, "
            f"so pacing weekly spend early helps avoid another overrun."
        )

    # 4. Month-over-month controllable category spike
    out_cat = outlier_info["outlier"]["category"] if outlier_info.get("has_large_outlier") else None
    for delta in analysis.get("category_deltas", []):
        if delta["category"] == out_cat:
            continue
        if delta["previous_amount"] > 0 and delta["difference"] > 0 and (delta["change_pct"] or 0) >= 25.0:
            recommendations.append(
                f"**Watch {delta['category']} growth:** Spending rose by "
                f"{format_currency(delta['difference'], curr)} (+{delta['change_pct']:.1f}%) "
                f"compared to {analysis['prev_month_label']}."
            )
            break

    # 5. Forecast overrun guidance (only when forecast is not skewed by single-day lump-sum)
    if (
        forecast.get("status") == "ok"
        and not forecast.get("is_skewed")
        and budgets.get("effective_total_limit", 0) > 0
    ):
        est = forecast["estimated_month_end"]
        limit_val = budgets["effective_total_limit"]
        days_rem = max(1, analysis["bounds"]["days_remaining"])
        if est > limit_val:
            daily_cut = (est - limit_val) / days_rem
            recommendations.append(
                f"**Forecast Alert:** To stay within your {format_currency(limit_val, curr)} monthly budget, "
                f"reduce projected spending by roughly {format_currency(daily_cut, curr)}/day "
                f"over the remaining {days_rem} day(s)."
            )

    # 6. Suggest setting budgets when none exist
    if not budgets.get("has_budgets"):
        suggest_base = target_cat or analysis.get("highest_category") or analysis.get("all_time_highest_category")
        if suggest_base:
            recommendations.append(
                f"**Set a Monthly Budget:** No {curr} budgets are configured yet. Setting a cap on "
                f"{suggest_base['category']} (currently {format_currency(suggest_base['amount'], curr)}) "
                "unlocks automatic 80% warnings and 100% alerts."
            )

    return recommendations[:5]


def build_financial_context(
    currency: str = "INR",
    ref_date: Optional[date] = None,
    include_forecast: bool = True,
) -> dict:
    """
    Build a complete, strictly currency-isolated financial context dictionary
    combining SQLite expenses, monthly & category analytics, budgets, and Prophet forecast.
    """
    clean_curr = (currency or "INR").strip().upper()
    expenses_df = database.get_all_expenses(currency=clean_curr)
    budgets_df = database.get_budgets(currency=clean_curr)

    spending_analysis = analyze_monthly_spending(expenses_df, currency=clean_curr, ref_date=ref_date)

    if include_forecast:
        try:
            raw_forecast = forecast_month_end_spending(currency=clean_curr, ref_date=ref_date)
        except Exception as exc:
            raw_forecast = {
                "status": "unavailable",
                "message": f"Prophet forecast unavailable: {exc}",
                "currency": clean_curr,
                "actual_to_date": spending_analysis["current_month_total"],
                "predicted_remaining": None,
                "estimated_month_end": None,
                "estimated_month_end_low": None,
                "estimated_month_end_high": None,
            }
    else:
        raw_forecast = {
            "status": "skipped",
            "message": "Forecast skipped.",
            "currency": clean_curr,
            "actual_to_date": spending_analysis["current_month_total"],
            "predicted_remaining": None,
            "estimated_month_end": None,
            "estimated_month_end_low": None,
            "estimated_month_end_high": None,
        }

    forecast_info = _annotate_forecast(raw_forecast, spending_analysis)

    budget_eval = evaluate_budgets(
        budgets_df=budgets_df,
        category_breakdown=spending_analysis["category_breakdown"],
        current_month_total=spending_analysis["current_month_total"],
        currency=clean_curr,
        forecast_info=forecast_info,
        prev_month_total=spending_analysis["prev_month_total"],
        prev_month_breakdown=spending_analysis["prev_month_category_breakdown"],
    )

    overspending = detect_overspending(spending_analysis, budget_eval, forecast_info)

    context = {
        "currency": clean_curr,
        "currency_symbol": CURRENCY_SYMBOLS.get(clean_curr, clean_curr),
        "ref_date": (ref_date or date.today()).isoformat(),
        "spending_analysis": spending_analysis,
        "forecast": forecast_info,
        "budget_evaluation": budget_eval,
        "overspending": overspending,
    }
    context["recommendations"] = generate_saving_recommendations(context)
    return context


# ---------------------------------------------------------
# Deterministic Offline Conversational Engine
# ---------------------------------------------------------

def _detect_category_in_question(q_lower: str) -> Optional[str]:
    """Match a standard expense category mentioned in the user's question."""
    category_aliases = {
        "Food & Dining": ["food", "dining", "restaurant", "eat", "meal", "lunch", "dinner", "coffee", "biryani"],
        "Groceries": ["grocer", "vegetable", "milk", "supermarket", "ration"],
        "Transportation": ["transport", "travel", "uber", "ola", "metro", "bus", "petrol", "fuel", "cab"],
        "Utilities & Bills": ["utilit", "bill", "electric", "water", "internet", "broadband", "mobile", "gas"],
        "Entertainment": ["entertain", "movie", "cinema", "netflix", "spotify", "game"],
        "Healthcare & Medical": ["health", "medical", "pharmacy", "medicine", "doctor", "hospital"],
        "Shopping": ["shop", "clothes", "shirt", "amazon", "flipkart", "shoes", "electronics"],
        "Education & Stationery": ["educat", "college", "tuition", "book", "stationery", "exam", "course", "fees"],
    }
    for cat in EXPENSE_CATEGORIES:
        if cat.lower() in q_lower:
            return cat
    for cat, keywords in category_aliases.items():
        if any(kw in q_lower for kw in keywords):
            return cat
    return None


def classify_question_intent(question: str) -> str:
    """Classify user question and natural variations into a distinct coaching intent."""
    q = (question or "").strip().lower()
    if not q:
        return "overview"

    has_forecast_kw = any(k in q for k in [
        "predict", "forecast", "month-end", "month end", "end of month",
        "projected", "projection", "expected spend", "estimate my spend"
    ])
    has_compare_kw = any(k in q for k in [
        "compare", "last month", "previous month", "month over month",
        "month-over-month", "vs last", "versus last"
    ])
    has_habits_kw = any(k in q for k in [
        "habit", "analyse", "analyze", "pattern", "behavior", "behaviour", "how do i spend"
    ])
    has_budget_kw = any(k in q for k in [
        "budget", "limit", "threshold", "80%", "100%", "exceed", "remaining", "how much left"
    ])
    has_overspend_kw = any(k in q for k in [
        "overspend", "spending too much", "too much", "over budget", "am i safe", "doing okay", "doing ok"
    ])
    has_highest_kw = any(k in q for k in [
        "where is my money going", "money going", "where am i spending",
        "most", "highest", "top category", "biggest", "largest", "breakdown"
    ])
    has_save_kw = any(k in q for k in [
        "save", "saving", "cut", "reduce", "tips", "advice", "recommend", "spend less"
    ])
    has_monthly_kw = any(k in q for k in [
        "how much", "spent this month", "this month", "monthly spend", "total spent", "so far"
    ])

    if has_forecast_kw:
        return "forecast"
    if has_compare_kw:
        return "month_comparison"
    if has_budget_kw and any(k in q for k in ["budget", "limit", "threshold", "80%", "100%", "exceed", "remaining"]):
        return "budget_status"
    if has_overspend_kw:
        return "overspending"
    if has_habits_kw:
        return "spending_habits"
    if has_highest_kw:
        return "highest_category"
    if has_save_kw:
        return "saving_advice"
    if has_monthly_kw:
        if _detect_category_in_question(q):
            return "category_detail"
        return "monthly_spending"
    if _detect_category_in_question(q):
        return "category_detail"

    return "overview"


def _answer_offline(question: str, context: dict) -> tuple[str, str]:
    """Generate a concise, assistant-style answer grounded strictly in SQLite & Prophet data."""
    curr = context["currency"]
    analysis = context["spending_analysis"]
    forecast = context["forecast"]
    budgets = context["budget_evaluation"]
    overspend = context["overspending"]
    recs = context["recommendations"]

    intent = classify_question_intent(question)

    if not analysis["has_any_data"]:
        base_msg = (
            f"No {curr} expenses are currently recorded in FinSmart AI as of {context['ref_date']}. "
            f"Because no spending data exists yet, I cannot assess overspending or generate a reliable forecast. "
            f"Add transactions manually or scan a receipt in {curr} to get started."
        )
        if intent == "budget_status" and budgets["has_budgets"]:
            limit_list = ", ".join(
                f"{b['category']}: {format_currency(b['monthly_limit'], curr)}"
                for b in budgets["items"]
            )
            return f"{base_msg}\n\nConfigured {curr} budgets: {limit_list} (0.0% used so far).", intent
        return base_msg, intent

    if intent == "highest_category":
        q_low = (question or "").lower()
        asks_single_top = any(k in q_low for k in ["highest", "top category", "biggest", "largest"]) and "going" not in q_low

        if analysis["category_breakdown"]:
            top_cat = analysis["highest_category"]
            outlier = analysis.get("outlier_info", {})
            if asks_single_top:
                msg = (
                    f"Your highest {curr} spending category in **{analysis['month_label']}** is "
                    f"**{top_cat['category']}** at **{format_currency(top_cat['amount'], curr)}** "
                    f"(**{top_cat['percentage']:.1f}%** of {format_currency(analysis['current_month_total'], curr)} MTD across {top_cat['count']} transaction{'s' if top_cat['count'] != 1 else ''})."
                )
                if outlier.get("has_large_outlier") and outlier.get("regular_breakdown"):
                    reg_top = outlier["regular_breakdown"][0]
                    msg += (
                        f"\n\nExcluding the one-time {format_currency(outlier['outlier']['amount'], curr)} "
                        f"{outlier['outlier']['category']} expense, your top everyday category is "
                        f"**{reg_top['category']}** ({format_currency(reg_top['amount'], curr)})."
                    )
                return msg, intent

            top_list = analysis["category_breakdown"][:3]
            bullets = "\n".join(
                f"- **{c['category']}:** {format_currency(c['amount'], curr)} ({c['percentage']:.1f}%, {c['count']} txn{'s' if c['count'] != 1 else ''})"
                for c in top_list
            )
            msg = (
                f"In **{analysis['month_label']}** (month-to-date), your {curr} spending totals "
                f"**{format_currency(analysis['current_month_total'], curr)}**, going mainly to:\n{bullets}"
            )
            if outlier.get("has_large_outlier"):
                reg_bd = outlier.get("regular_breakdown", [])
                if reg_bd:
                    msg += (
                        f"\n\n*Note: Excluding your one-time {outlier['outlier']['category']} expense "
                        f"({format_currency(outlier['outlier']['amount'], curr)}), everyday spending is "
                        f"**{format_currency(outlier['regular_total'], curr)}**, led by **{reg_bd[0]['category']}** "
                        f"({format_currency(reg_bd[0]['amount'], curr)}).*"
                    )
            return msg, intent

        hist_list = analysis["all_time_category_breakdown"][:3]
        if asks_single_top and hist_list:
            top_h = hist_list[0]
            return (
                f"No {curr} transactions are recorded in **{analysis['month_label']}** yet ({format_currency(0.0, curr)}). "
                f"Across earlier {curr} history ({format_currency(analysis['all_time_total'], curr)} total), your highest category was "
                f"**{top_h['category']}** at **{format_currency(top_h['amount'], curr)}** ({top_h['percentage']:.1f}%).",
                intent,
            )
        bullets = "\n".join(
            f"- **{c['category']}:** {format_currency(c['amount'], curr)} ({c['percentage']:.1f}%)"
            for c in hist_list
        )
        return (
            f"No {curr} transactions have been recorded in **{analysis['month_label']}** yet ({format_currency(0.0, curr)}).\n\n"
            f"Across earlier {curr} history ({format_currency(analysis['all_time_total'], curr)} total), your money went mostly to:\n{bullets}",
            intent,
        )

    if intent == "spending_habits":
        small = analysis.get("small_purchases", {})
        top_freq = analysis.get("top_frequent_category")
        if analysis["current_month_count"] > 0:
            avg_txn = analysis["current_month_total"] / analysis["current_month_count"]
            top = analysis["highest_category"]
            outlier = analysis.get("outlier_info", {})
            bullets = [
                f"**{analysis['month_label']} Activity:** {analysis['current_month_count']} {curr} transactions across "
                f"{analysis['current_month_unique_days']} active day(s) (overall avg **{format_currency(avg_txn, curr)}**).",
                f"**Major Category:** **{top['category']}** accounts for **{top['percentage']:.1f}%** ({format_currency(top['amount'], curr)}).",
            ]
            if outlier.get("has_large_outlier"):
                bullets.append(
                    f"**One-Time vs Everyday Mix:** Excluding the single {format_currency(outlier['outlier']['amount'], curr)} "
                    f"{outlier['outlier']['category']} expense, your {outlier['regular_count']} regular purchases total "
                    f"**{format_currency(outlier['regular_total'], curr)}** (avg {format_currency(analysis.get('regular_mean', 0.0), curr)}, "
                    f"{format_currency(analysis.get('regular_discretionary_total', 0.0), curr)} discretionary vs "
                    f"{format_currency(analysis.get('regular_essential_total', 0.0), curr)} essential)."
                )
            else:
                bullets.append(
                    f"**Essential vs Discretionary:** {format_currency(analysis['essential_total'], curr)} essential vs "
                    f"{format_currency(analysis['discretionary_total'], curr)} discretionary."
                )
            if small.get("count", 0) >= 2:
                bullets.append(
                    f"**Frequent Small Purchases:** {small['count']} entries <= {format_currency(small['threshold'], curr)} "
                    f"totaling **{format_currency(small['total'], curr)}**"
                    + (f" (most frequent category: **{top_freq['category']}**, {top_freq['count']} txns)." if top_freq else ".")
                )
            if not budgets["has_budgets"]:
                bullets.append(f"**Budgets:** None set for {curr} yet — adding limits will track thresholds automatically.")
            return "\n".join(f"- {b}" for b in bullets), intent

        avg_hist = analysis["all_time_total"] / max(1, analysis["all_time_count"])
        hist_top = analysis["all_time_highest_category"]
        small_note = (
            f" Small purchases (<= {format_currency(small['threshold'], curr)}) account for {small['count']} entries totaling {format_currency(small['total'], curr)}."
            if small.get("count", 0) >= 2 else ""
        )
        return (
            f"No {curr} transactions are logged for **{analysis['month_label']}** yet, so current-month habits cannot be measured.\n\n"
            f"Based on your earlier {curr} history (**{analysis['all_time_count']}** transactions, averaging **{format_currency(avg_hist, curr)}**): "
            f"**{hist_top['category']}** led at **{hist_top['percentage']:.1f}%** ({format_currency(hist_top['amount'], curr)}), "
            f"with {format_currency(analysis['discretionary_total'], curr)} discretionary vs {format_currency(analysis['essential_total'], curr)} essential.{small_note}",
            intent,
        )

    if intent == "month_comparison":
        curr_amt = analysis["current_month_total"]
        prev_amt = analysis["prev_month_total"]
        days_el = analysis["bounds"]["days_elapsed"]

        if prev_amt <= 0:
            return (
                f"In **{analysis['month_label']}** (month-to-date, days 1–{days_el}), you spent **{format_currency(curr_amt, curr)}**. "
                f"There are no {curr} records in **{analysis['prev_month_label']}** to compare against.",
                intent,
            )

        if curr_amt == 0:
            msg = (
                f"No {curr} transactions have been recorded in **{analysis['month_label']}** yet "
                f"(month-to-date: **{format_currency(0.0, curr)}** across days 1–{days_el}).\n\n"
                f"By comparison, completed **{analysis['prev_month_label']}** totaled **{format_currency(prev_amt, curr)}** "
                f"across {analysis['prev_month_count']} transactions."
            )
            if analysis.get("prev_month_highest_category"):
                ph = analysis["prev_month_highest_category"]
                msg += f" {ph['category']} was highest at {format_currency(ph['amount'], curr)}."
            return msg, intent

        diff = analysis["month_change_amount"]
        pct = abs(analysis["month_change_pct"] or 0.0)
        direction = "higher" if diff > 0 else ("lower" if diff < 0 else "equal")
        lines = [
            f"**{analysis['month_label']} (month-to-date, days 1–{days_el}):** **{format_currency(curr_amt, curr)}** "
            f"({analysis['current_month_count']} transactions) vs **completed {analysis['prev_month_label']}:** "
            f"**{format_currency(prev_amt, curr)}** ({analysis['prev_month_count']} transactions) — **{pct:.1f}% {direction}**."
        ]
        same_prev = analysis.get("prev_month_same_period_total", 0.0)
        outlier = analysis.get("outlier_info", {})
        if same_prev > 0:
            lines.append(
                f"For an apples-to-apples pace check, days 1–{days_el} of {analysis['prev_month_label']} totaled **{format_currency(same_prev, curr)}**."
            )
        if outlier.get("has_large_outlier"):
            reg_total = outlier["regular_total"]
            pace_note = ""
            if same_prev > 0:
                reg_diff = ((reg_total - same_prev) / same_prev) * 100.0
                pace_dir = "higher" if reg_diff >= 0 else "lower"
                pace_note = f" ({abs(reg_diff):.1f}% {pace_dir} than days 1–{days_el} of {analysis['prev_month_label']})"
            lines.append(
                f"Note that **{format_currency(outlier['outlier']['amount'], curr)}** of this month's increase is a one-time "
                f"{outlier['outlier']['category']} expense; everyday spending is **{format_currency(reg_total, curr)}**{pace_note}."
            )
        return "\n\n".join(lines), intent

    if intent == "monthly_spending":
        lines = [
            f"In **{analysis['month_label']}** (month-to-date through {context['ref_date']}), you have spent "
            f"**{format_currency(analysis['current_month_total'], curr)}** across **{analysis['current_month_count']}** {curr} transaction(s)."
        ]
        outlier = analysis.get("outlier_info", {})
        if outlier.get("has_large_outlier"):
            lines.append(
                f"That includes a {format_currency(outlier['outlier']['amount'], curr)} {outlier['outlier']['category']} expense; "
                f"remaining everyday spending is **{format_currency(outlier['regular_total'], curr)}**."
            )
        if analysis["current_month_count"] == 0 and analysis["prev_month_total"] > 0:
            lines.append(
                f"No {curr} transactions are logged this month yet. Completed **{analysis['prev_month_label']}** totaled "
                f"{format_currency(analysis['prev_month_total'], curr)}, and all-time recorded {curr} history totals {format_currency(analysis['all_time_total'], curr)}."
            )
        elif analysis["prev_month_total"] > 0:
            diff = analysis["month_change_amount"]
            sign = "+" if diff >= 0 else "-"
            lines.append(
                f"Completed **{analysis['prev_month_label']}** totaled {format_currency(analysis['prev_month_total'], curr)} "
                f"({sign}{format_currency(abs(diff), curr)}, {sign}{abs(analysis['month_change_pct']):.1f}%). "
                f"All-time {curr} total across recorded history: **{format_currency(analysis['all_time_total'], curr)}**."
            )
        elif analysis["all_time_total"] > analysis["current_month_total"]:
            lines.append(
                f"All-time {curr} total across recorded history: **{format_currency(analysis['all_time_total'], curr)}**."
            )
        return "\n\n".join(lines), intent

    if intent == "forecast":
        if forecast.get("status") == "ok":
            est = forecast["estimated_month_end"]
            low = forecast["estimated_month_end_low"]
            high = forecast["estimated_month_end_high"]
            rem = forecast.get("predicted_remaining", 0.0)
            rel_level = forecast.get("reliability_level", "low")
            ds_info = forecast.get("data_summary", {})
            msg = (
                f"For **{analysis['month_label']}** ({curr}), Prophet gives an **Estimated Month-End Total** of roughly "
                f"**{format_currency(est, curr)}** (actual to date: {format_currency(forecast['actual_to_date'], curr)} + "
                f"predicted remaining: {format_currency(rem, curr)}; 80% range: {format_currency(low, curr)} – {format_currency(high, curr)})."
            )
            if forecast.get("outliers") and forecast.get("unadjusted_comparison"):
                out_list = forecast["outliers"]
                out_desc = ", ".join(
                    f"{format_currency(o['amount'], curr)} ({o['description']})" for o in out_list[:2]
                )
                unadj_est = forecast["unadjusted_comparison"]["estimated_month_end"]
                msg += (
                    f"\n\n🔍 **Exceptional Expense Adjustment:** One-time expense(s) ({out_desc}) were isolated "
                    f"from future daily trend fitting so they do not inflate remaining days (raw unadjusted Prophet would estimate "
                    f"{format_currency(unadj_est, curr)})."
                )
            if forecast.get("is_skewed"):
                msg += (
                    f"\n\n⚠️ **Caution:** This estimate is **not guaranteed** and may still be skewed because "
                    f"{forecast['skew_reason']}."
                )
            reasons = forecast.get("reliability_reasons", [])
            reason_note = f" Reasons: {' '.join(reasons)}" if reasons else ""
            msg += (
                f"\n\n*Reliability: **{rel_level.title()}** "
                f"({ds_info.get('active_days', 0)} active day(s) over {ds_info.get('span_days', 0)} calendar days). "
                f"This is a statistical trend estimate, not a guaranteed final total.*{reason_note}"
            )
            return msg, intent

        return (
            f"A reliable {curr} Prophet month-end forecast is currently unavailable due to insufficient daily history: "
            f"{forecast.get('message', 'insufficient daily data')} "
            f"Your recorded spend in **{analysis['month_label']}** so far is **{format_currency(analysis['current_month_total'], curr)}**.",
            intent,
        )

    if intent == "budget_status":
        if not budgets["has_budgets"]:
            active_cats = ", ".join(c["category"] for c in budgets.get("unbudgeted_categories", []))
            msg = (
                f"No monthly budgets are configured for **{curr}** yet (I do not invent default limits). "
                f"Your {analysis['month_label']} spend so far is **{format_currency(analysis['current_month_total'], curr)}**."
            )
            if active_cats:
                msg += f"\n- **Unbudgeted active categories:** {active_cats}."
            if forecast.get("status") == "ok" and not forecast.get("is_skewed"):
                msg += f"\n- Prophet estimates roughly **{format_currency(forecast['estimated_month_end'], curr)}** by month-end."
            msg += "\n\nSetting category or Overall budgets will enable automatic 80% warnings and 100% exceedance alerts."
            return msg, intent

        status_lines = [f"**{curr} Budget Status ({analysis['month_label']}):**"]
        if analysis["current_month_count"] == 0:
            status_lines.append(
                f"No {curr} transactions are recorded in **{analysis['month_label']}** yet, so current-month budget usage is at 0.0%."
            )
        for item in budgets["items"]:
            if item["status"] == "exceeded_100":
                tag = f"EXCEEDED (>=100%, over by {format_currency(abs(item['remaining']), curr)})"
            elif item["status"] == "warning_80":
                tag = f"WARNING (>=80%, {format_currency(item['remaining'], curr)} left)"
            else:
                tag = f"Within Budget ({format_currency(item['remaining'], curr)} remaining)"
            status_lines.append(
                f"- **{item['category']}** [{tag}]: {format_currency(item['spent'], curr)} / "
                f"{format_currency(item['monthly_limit'], curr)} ({item['utilization_pct']:.1f}%)"
            )

        if budgets.get("unbudgeted_categories"):
            unb = ", ".join(
                f"{u['category']} ({format_currency(u['spent'], curr)})"
                for u in budgets["unbudgeted_categories"]
            )
            status_lines.append(f"- **No category budget set:** {unb}")

        if budgets.get("prev_month_exceeded") and analysis["current_month_count"] == 0:
            for p_ex in budgets["prev_month_exceeded"]:
                status_lines.append(
                    f"- **Completed {analysis['prev_month_label']} note:** {p_ex['category']} reached "
                    f"{format_currency(p_ex['prev_spent'], curr)} ({p_ex['prev_util_pct']:.1f}%), exceeding the "
                    f"{format_currency(p_ex['monthly_limit'], curr)} limit by {format_currency(p_ex['prev_over_by'], curr)}."
                )

        if budgets["projected_exceedances"]:
            proj_msg = "; ".join(
                f"{p['category']} estimated to exceed by ~{format_currency(p['projected_overrun'], curr)}"
                for p in budgets["projected_exceedances"]
            )
            status_lines.append(f"- **Forecast Risk (estimate only):** {proj_msg}.")
        elif forecast.get("status") == "ok" and not forecast.get("is_skewed") and budgets.get("effective_total_limit", 0) > 0:
            status_lines.append(
                f"- **Forecast Check:** Prophet's month-end estimate ({format_currency(forecast['estimated_month_end'], curr)}) "
                f"is currently within your {format_currency(budgets['effective_total_limit'], curr)} limit."
            )
        return "\n".join(status_lines), intent

    if intent == "overspending":
        # Never claim the user is financially safe when current-month spending data is missing
        if analysis["current_month_count"] == 0:
            msg = (
                f"No {curr} transactions have been recorded for **{analysis['month_label']}** yet, "
                f"so I cannot confirm whether your current-month spending is on track."
            )
            if analysis["prev_month_total"] > 0:
                msg += (
                    f"\n\nFor context, completed **{analysis['prev_month_label']}** totaled "
                    f"**{format_currency(analysis['prev_month_total'], curr)}**."
                )
            if budgets.get("prev_month_exceeded"):
                p_ex = budgets["prev_month_exceeded"][0]
                msg += (
                    f" That exceeded your **{p_ex['category']}** budget ({format_currency(p_ex['monthly_limit'], curr)}) "
                    f"by **{format_currency(p_ex['prev_over_by'], curr)}**, so pacing early this month is wise."
                )
            return msg, intent

        if overspend["has_alerts"]:
            bullet_list = "\n".join(f"- {s}" for s in overspend["signals"])
            extra = ""
            if not budgets["has_budgets"]:
                extra = f"\n\n*(No {curr} monthly budgets are configured yet—setting category limits helps separate planned lump-sum expenses from overspending.)*"
            return (
                f"Here is what stands out for **{curr}** in **{analysis['month_label']}**:\n{bullet_list}{extra}",
                intent,
            )

        msg = (
            f"Your recorded {curr} spending in **{analysis['month_label']}** "
            f"({format_currency(analysis['current_month_total'], curr)}) shows no overspending warnings so far."
        )
        if not budgets["has_budgets"]:
            msg += " *(Note: no monthly budgets are configured yet, so 80%/100% threshold checks are inactive.)*"
        return msg, intent

    if intent == "saving_advice":
        bullet_recs = "\n".join(f"- {r}" for r in recs)
        return f"**Personalized {curr} Saving Recommendations:**\n{bullet_recs}", intent

    if intent == "category_detail":
        target_cat = _detect_category_in_question(question.lower())
        if target_cat:
            curr_item = next((c for c in analysis["category_breakdown"] if c["category"] == target_cat), None)
            prev_item = next((c for c in analysis["prev_month_category_breakdown"] if c["category"] == target_cat), None)
            all_item = next((c for c in analysis["all_time_category_breakdown"] if c["category"] == target_cat), None)
            mtd_amt = curr_item["amount"] if curr_item else 0.0
            mtd_pct = curr_item["percentage"] if curr_item else 0.0
            all_amt = all_item["amount"] if all_item else 0.0

            msg = (
                f"In **{analysis['month_label']}**, you spent **{format_currency(mtd_amt, curr)}** on **{target_cat}** "
                f"({mtd_pct:.1f}% of monthly {curr} spend)."
            )
            cat_budget = next((b for b in budgets.get("items", []) if b["category"] == target_cat), None)
            if cat_budget:
                msg += (
                    f" Budget status: {format_currency(cat_budget['spent'], curr)} / "
                    f"{format_currency(cat_budget['monthly_limit'], curr)} "
                    f"({format_currency(cat_budget['remaining'], curr)} remaining)."
                )
            elif prev_item:
                msg += f" In completed {analysis['prev_month_label']}, {target_cat} was {format_currency(prev_item['amount'], curr)}."
            if all_amt > mtd_amt:
                msg += f" All-time {curr} total: {format_currency(all_amt, curr)}."
            return msg, intent

    # Default overview
    highest = analysis["highest_category"] or analysis["all_time_highest_category"]
    top_label = "Top category this month" if analysis["highest_category"] else "Historical top category"
    top_text = (
        f"{top_label}: **{highest['category']}** ({format_currency(highest['amount'], curr)})."
        if highest else ""
    )
    if forecast.get("status") == "ok":
        rel = forecast.get("reliability_level", "low")
        fc_text = (
            f"Prophet trend estimate: ~**{format_currency(forecast['estimated_month_end'], curr)}** "
            f"({rel} confidence — statistical estimate, not guaranteed)."
        )
    else:
        fc_text = "Prophet forecast unavailable (needs >= 5 days of varied daily transactions)."

    return (
        f"**{curr} Snapshot ({analysis['month_label']}):**\n"
        f"- **Month-to-Date Spend:** {format_currency(analysis['current_month_total'], curr)} "
        f"({analysis['current_month_count']} transactions)\n"
        f"- **Completed {analysis['prev_month_label']}:** {format_currency(analysis['prev_month_total'], curr)}\n"
        f"- {top_text}\n"
        f"- {fc_text}"
    ), "overview"


# ---------------------------------------------------------
# Optional LLM Enhancement Architecture
# ---------------------------------------------------------

def is_llm_configured() -> bool:
    """Return True only when optional LLM enhancement is explicitly enabled and configured."""
    if os.getenv("FINSMART_ENABLE_LLM", "").strip().lower() not in ("1", "true", "yes"):
        return False
    return bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("FINSMART_OLLAMA_MODEL")
    )


def _build_llm_prompt(question: str, context: dict, offline_answer: str) -> str:
    """Construct a strict grounded prompt preventing fabricated financial figures."""
    summary_payload = {
        "currency": context["currency"],
        "ref_date": context["ref_date"],
        "month_label": context["spending_analysis"]["month_label"],
        "current_month_total": context["spending_analysis"]["current_month_total"],
        "prev_month_label": context["spending_analysis"]["prev_month_label"],
        "prev_month_total": context["spending_analysis"]["prev_month_total"],
        "highest_category": context["spending_analysis"]["highest_category"],
        "category_breakdown": context["spending_analysis"]["category_breakdown"],
        "outlier_info": context["spending_analysis"].get("outlier_info"),
        "forecast_status": context["forecast"].get("status"),
        "estimated_month_end": context["forecast"].get("estimated_month_end"),
        "forecast_is_skewed": context["forecast"].get("is_skewed"),
        "budget_warnings_80": context["budget_evaluation"].get("warnings_80"),
        "budget_exceeded_100": context["budget_evaluation"].get("exceeded_100"),
        "unbudgeted_categories": context["budget_evaluation"].get("unbudgeted_categories"),
    }
    return (
        "You are FinSmart AI Financial Coach. Answer concisely using ONLY the verified "
        "SQLite & Prophet figures below. Never invent amounts, dates, or categories.\n\n"
        f"VERIFIED DATA:\n{json.dumps(summary_payload, indent=2)}\n\n"
        f"BASELINE ANALYSIS:\n{offline_answer}\n\n"
        f"USER QUESTION: {question}"
    )


def _call_optional_llm(
    question: str,
    context: dict,
    offline_answer: str,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> Optional[str]:
    """
    Attempt optional LLM phrasing using a user-supplied callable or local/env provider.
    Always fails safe to None so offline coaching continues seamlessly.
    """
    prompt = _build_llm_prompt(question, context, offline_answer)

    if llm_fn is not None:
        try:
            reply = llm_fn(prompt)
            if reply and str(reply).strip():
                return str(reply).strip()
        except Exception:
            return None

    if not is_llm_configured():
        return None

    ollama_model = os.getenv("FINSMART_OLLAMA_MODEL", "").strip()
    if ollama_model:
        try:
            host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            body = json.dumps({"model": ollama_model, "prompt": prompt, "stream": False}).encode("utf-8")
            req = urllib.request.Request(
                f"{host}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data.get("response", "").strip()
                if text:
                    return text
        except Exception:
            return None

    return None


def answer_financial_question(
    question: str,
    currency: str = "INR",
    ref_date: Optional[date] = None,
    context: Optional[dict] = None,
    use_llm: bool = False,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> dict:
    """
    Answer a user's financial question using verified SQLite + Prophet data.
    Works 100% offline by default; optionally enhances phrasing via LLM if enabled.
    """
    clean_curr = (currency or "INR").strip().upper()
    ctx = context or build_financial_context(currency=clean_curr, ref_date=ref_date)

    offline_answer, intent = _answer_offline(question, ctx)
    final_answer = offline_answer
    mode = "offline_deterministic"

    if use_llm or llm_fn is not None:
        enhanced = _call_optional_llm(question, ctx, offline_answer, llm_fn=llm_fn)
        if enhanced:
            final_answer = enhanced
            mode = "llm_enhanced"

    return {
        "answer": final_answer,
        "intent": intent,
        "currency": ctx["currency"],
        "mode": mode,
        "context": ctx,
    }
