"""
forecaster.py - Prophet Month-End Spending Forecaster for FinSmart AI
Aggregates daily expenses for a single currency (with zero-spending day fill),
detects exceptional one-time expenses without altering stored SQLite records,
fits a constrained Prophet model, compares against unadjusted/baseline estimates,
and provides holdout backtesting and reliability explanations.
"""

from datetime import date, timedelta
import calendar
import logging
import numpy as np
import pandas as pd
from prophet import Prophet

import database

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

MIN_UNIQUE_DAYS = 5


def get_month_bounds(ref_date: date | None = None) -> tuple[date, date, date]:
    current = ref_date or date.today()
    first_day = current.replace(day=1)
    last_day_num = calendar.monthrange(current.year, current.month)[1]
    last_day = current.replace(day=last_day_num)
    return first_day, current, last_day


def _load_clean_transactions(currency: str, end_date: date | None = None) -> pd.DataFrame:
    """Load valid positive transactions for one currency up to end_date (prevents future leakage)."""
    clean_curr = (currency or "INR").strip().upper()
    df = database.get_all_expenses(currency=clean_curr)
    if df.empty:
        return pd.DataFrame(columns=["id", "expense_date", "amount", "category", "description", "currency", "ds"])

    working = df.copy()
    working["parsed_date"] = pd.to_datetime(working["expense_date"], errors="coerce")
    working["amount_num"] = pd.to_numeric(working["amount"], errors="coerce")
    working = working.dropna(subset=["parsed_date", "amount_num"])
    working = working[working["amount_num"] > 0].copy()
    if working.empty:
        return pd.DataFrame(columns=["id", "expense_date", "amount", "category", "description", "currency", "ds"])

    working["ds"] = working["parsed_date"].dt.normalize()
    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
        working = working[working["ds"] <= end_ts].copy()

    return working.sort_values("ds").reset_index(drop=True)


def prepare_daily_series(
    currency: str,
    end_date: date | None = None,
    fill_missing_zeros: bool = True,
) -> pd.DataFrame:
    """
    Aggregate transactions into daily totals for one currency.
    Multiple transactions on the same day are summed. Missing days between the first
    recorded date and end_date are explicitly filled with 0.0 when fill_missing_zeros=True.
    """
    working = _load_clean_transactions(currency, end_date=end_date)
    if working.empty:
        return pd.DataFrame(columns=["ds", "y", "txn_count", "is_zero_day"])

    daily_active = (
        working.groupby("ds", as_index=False)
        .agg(y=("amount_num", "sum"), txn_count=("amount_num", "count"))
        .sort_values("ds")
        .reset_index(drop=True)
    )
    daily_active["y"] = daily_active["y"].astype(float)

    if not fill_missing_zeros:
        daily_active["is_zero_day"] = False
        return daily_active

    start_ds = daily_active["ds"].min()
    last_recorded = daily_active["ds"].max()
    target_end = pd.Timestamp(end_date) if end_date is not None else last_recorded
    end_ds = max(last_recorded, target_end)

    full_grid = pd.DataFrame({"ds": pd.date_range(start=start_ds, end=end_ds, freq="D")})
    merged = full_grid.merge(daily_active, on="ds", how="left")
    merged["y"] = merged["y"].fillna(0.0).astype(float)
    merged["txn_count"] = merged["txn_count"].fillna(0).astype(int)
    merged["is_zero_day"] = merged["txn_count"] == 0
    return merged


def detect_exceptional_expenses(currency: str, end_date: date | None = None) -> dict:
    """
    Identify unusually large one-time transactions (e.g. annual fees, electronics)
    without altering SQLite records, and build an outlier-adjusted transaction table.
    """
    txns = _load_clean_transactions(currency, end_date=end_date)
    if len(txns) < 4:
        return {"has_outliers": False, "outliers": [], "adjusted_txns": txns}

    amounts = txns["amount_num"].astype(float)
    total_spend = float(amounts.sum())
    q1 = float(amounts.quantile(0.25))
    q3 = float(amounts.quantile(0.75))
    iqr = max(0.0, q3 - q1)
    med = float(amounts.median())
    abs_dev = (amounts - med).abs()
    mad = float(abs_dev.median())

    outliers = []
    outlier_mask = pd.Series(False, index=txns.index)

    for idx, row in txns.iterrows():
        amt = float(row["amount_num"])
        rest = amounts.drop(index=idx)
        rest_med = float(rest.median()) if not rest.empty else 0.0

        # Robust scale threshold: large multiple of typical transaction AND outside IQR/MAD fence
        fence = q3 + 4.0 * iqr
        mod_z = (0.6745 * (amt - med) / mad) if mad > 0 else (amt / max(med, 1.0))
        is_extreme = (
            amt >= max(5.0 * max(rest_med, 1.0), fence)
            and mod_z >= 5.0
            and (amt / max(total_spend, 1.0)) >= 0.25
        )
        if is_extreme:
            outlier_mask.loc[idx] = True
            outliers.append({
                "id": int(row["id"]) if pd.notna(row["id"]) else None,
                "date": row["ds"].strftime("%Y-%m-%d"),
                "amount": amt,
                "category": str(row.get("category", "")),
                "description": str(row.get("description", "")),
            })

    adjusted_txns = txns.loc[~outlier_mask].copy()
    return {
        "has_outliers": len(outliers) > 0,
        "outliers": outliers,
        "adjusted_txns": adjusted_txns,
    }


def _series_from_txns(txns: pd.DataFrame, start_ds: pd.Timestamp, end_ds: pd.Timestamp) -> pd.DataFrame:
    """Build zero-filled daily DataFrame over explicit [start_ds, end_ds] from transactions."""
    full_grid = pd.DataFrame({"ds": pd.date_range(start=start_ds, end=end_ds, freq="D")})
    if txns.empty:
        full_grid["y"] = 0.0
        return full_grid
    daily = txns.groupby("ds", as_index=False)["amount_num"].sum().rename(columns={"amount_num": "y"})
    merged = full_grid.merge(daily, on="ds", how="left")
    merged["y"] = merged["y"].fillna(0.0).astype(float)
    return merged


def _max_consecutive_zero_gap(daily_df: pd.DataFrame) -> int:
    """Longest streak of consecutive zero-spending/unlogged days in daily_df."""
    if daily_df.empty:
        return 0
    best = 0
    curr = 0
    for is_zero in daily_df["is_zero_day"]:
        if is_zero:
            curr += 1
            best = max(best, curr)
        else:
            curr = 0
    return best


def _fit_prophet_predict(
    train_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    active_days: int,
    span_days: int,
) -> pd.DataFrame:
    """Fit a conservative Prophet model appropriate for personal expense series length."""
    use_flat = (active_days < 14) or (span_days < 28)
    weekly = (span_days >= 14) and (active_days >= 10)

    model = Prophet(
        growth="flat" if use_flat else "linear",
        changepoint_prior_scale=0.02 if not use_flat else 0.05,
        daily_seasonality=False,
        weekly_seasonality=weekly,
        yearly_seasonality=False,
        interval_width=0.80,
    )
    model.fit(train_df[["ds", "y"]])
    raw_fc = model.predict(pd.DataFrame({"ds": future_dates}))
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        raw_fc[col] = raw_fc[col].clip(lower=0.0)
    return raw_fc[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def _compute_reliability(
    active_days: int,
    span_days: int,
    max_gap_days: int,
    curr_month_active_days: int,
    has_outliers: bool,
    is_month_complete: bool,
) -> tuple[str, list[str]]:
    """Classify forecast reliability honestly and list specific limiting factors."""
    reasons = []
    active_ratio = active_days / max(span_days, 1)

    if is_month_complete:
        reasons.append("The target month is already complete; remaining month-end prediction is 0.00.")

    if active_days < 10:
        reasons.append(f"Limited active history ({active_days} spending days recorded).")
    if span_days < 21:
        reasons.append(f"Short observation window ({span_days} calendar days total).")
    if active_ratio < 0.35:
        reasons.append(f"Sparse logging density ({active_days}/{span_days} days have transactions).")
    if max_gap_days >= 10:
        reasons.append(f"Contains a {max_gap_days}-day gap with no recorded transactions.")
    if curr_month_active_days == 0:
        reasons.append("No expenses recorded in the current month yet; projection reflects past daily pace only.")
    elif curr_month_active_days <= 2 and not is_month_complete:
        reasons.append(f"Only {curr_month_active_days} spending day(s) recorded in the current month so far.")
    if has_outliers:
        reasons.append("Exceptional one-time expense detected; everyday trend was isolated from the spike.")

    if (
        active_days < 10
        or span_days < 14
        or active_ratio < 0.35
        or max_gap_days >= 10
        or curr_month_active_days == 0
    ):
        level = "low"
    elif active_days < 20 or span_days < 28 or has_outliers or curr_month_active_days <= 2:
        level = "moderate"
    else:
        level = "high"

    return level, reasons


def forecast_month_end_spending(currency: str = "INR", ref_date: date | None = None) -> dict:
    """
    Forecast month-end expenditure for one currency using Prophet on a zero-filled
    daily series truncated at ref_date. Detects one-time exceptional expenses and returns
    both the spike-adjusted regular forecast and an unadjusted Prophet comparison.
    """
    clean_curr = (currency or "INR").strip().upper()
    month_start, as_of_date, month_end = get_month_bounds(ref_date)
    daily_df = prepare_daily_series(clean_curr, end_date=as_of_date, fill_missing_zeros=True)

    if daily_df.empty:
        actual_to_date = 0.0
        active_days = 0
        zero_days = 0
        span_days = 0
        curr_month_active_days = 0
        max_gap_days = 0
    else:
        mask_mtd = (daily_df["ds"].dt.date >= month_start) & (daily_df["ds"].dt.date <= as_of_date)
        actual_to_date = float(daily_df.loc[mask_mtd, "y"].sum())
        active_days = int((daily_df["y"] > 0).sum())
        zero_days = int((daily_df["y"] == 0).sum())
        span_days = int(len(daily_df))
        curr_month_active_days = int((mask_mtd & (daily_df["y"] > 0)).sum())
        max_gap_days = _max_consecutive_zero_gap(daily_df)

    is_month_complete = as_of_date >= month_end
    remaining_days_count = max(0, (month_end - as_of_date).days)

    data_summary = {
        "active_days": active_days,
        "zero_days": zero_days,
        "span_days": span_days,
        "current_month_active_days": curr_month_active_days,
        "max_gap_days": max_gap_days,
        "remaining_days": remaining_days_count,
        "is_month_complete": is_month_complete,
    }

    if active_days < MIN_UNIQUE_DAYS:
        return {
            "status": "insufficient_data",
            "message": (
                f"Need at least {MIN_UNIQUE_DAYS} distinct days with recorded {clean_curr} transactions "
                f"to generate a Prophet forecast (currently {active_days} active day(s) found)."
            ),
            "currency": clean_curr,
            "actual_to_date": actual_to_date,
            "predicted_remaining": None,
            "estimated_month_end": None,
            "estimated_month_end_low": None,
            "estimated_month_end_high": None,
            "daily_history": daily_df,
            "forecast_df": pd.DataFrame(),
            "month_start": month_start,
            "month_end": month_end,
            "as_of_date": as_of_date,
            "reliability_level": "insufficient",
            "reliability_reasons": [f"Only {active_days} active day(s) recorded (minimum {MIN_UNIQUE_DAYS} required)."],
            "outliers": [],
            "unadjusted_comparison": None,
            "baseline_month_end": None,
            "data_summary": data_summary,
            "model_used": None,
        }

    active_amounts = daily_df.loc[daily_df["y"] > 0, "y"]
    if active_amounts.nunique() <= 1:
        return {
            "status": "insufficient_data",
            "message": (
                f"Recorded {clean_curr} daily totals have no variation yet, so a statistical "
                f"trend forecast would be misleading. Add varied daily expenses to forecast."
            ),
            "currency": clean_curr,
            "actual_to_date": actual_to_date,
            "predicted_remaining": None,
            "estimated_month_end": None,
            "estimated_month_end_low": None,
            "estimated_month_end_high": None,
            "daily_history": daily_df,
            "forecast_df": pd.DataFrame(),
            "month_start": month_start,
            "month_end": month_end,
            "as_of_date": as_of_date,
            "reliability_level": "insufficient",
            "reliability_reasons": ["Zero variation across recorded daily totals."],
            "outliers": [],
            "unadjusted_comparison": None,
            "baseline_month_end": None,
            "data_summary": data_summary,
            "model_used": None,
        }

    outlier_check = detect_exceptional_expenses(clean_curr, end_date=as_of_date)
    outliers = outlier_check["outliers"]

    start_ds = daily_df["ds"].min()
    end_hist_ds = daily_df["ds"].max()
    chart_start_ds = min(start_ds, pd.Timestamp(month_start))
    chart_end_ds = max(pd.Timestamp(month_end), end_hist_ds)
    full_dates = pd.date_range(start=chart_start_ds, end=chart_end_ds, freq="D")

    # Build outlier-adjusted training series if extreme one-time expenses were found
    unadjusted_comparison = None
    if outlier_check["has_outliers"] and not outlier_check["adjusted_txns"].empty:
        adj_daily = _series_from_txns(outlier_check["adjusted_txns"], start_ds, end_hist_ds)
        adj_active = int((adj_daily["y"] > 0).sum())
        if adj_active >= 2 and adj_daily["y"].nunique() > 1:
            train_df = adj_daily
            train_active = adj_active
            model_used = "Prophet (Outlier-Adjusted Everyday Trend)"
        else:
            train_df = daily_df[["ds", "y"]]
            train_active = active_days
            model_used = "Prophet (Raw Series Fallback)"
    else:
        train_df = daily_df[["ds", "y"]]
        train_active = active_days
        model_used = "Prophet (Flat Level)" if (active_days < 14 or span_days < 28) else "Prophet (Damped Trend)"

    if "Flat" not in model_used and not outlier_check["has_outliers"]:
        model_used = "Prophet (Damped Trend)"

    primary_fc = _fit_prophet_predict(train_df, full_dates, train_active, span_days)

    # Also compute unadjusted Prophet comparison when outlier adjustment was applied
    if outlier_check["has_outliers"]:
        raw_fc = _fit_prophet_predict(daily_df[["ds", "y"]], full_dates, active_days, span_days)
        raw_rem_mask = (raw_fc["ds"].dt.date > as_of_date) & (raw_fc["ds"].dt.date <= month_end)
        raw_rem = 0.0 if is_month_complete else float(raw_fc.loc[raw_rem_mask, "yhat"].sum())
        unadjusted_comparison = {
            "predicted_remaining": max(0.0, raw_rem),
            "estimated_month_end": actual_to_date + max(0.0, raw_rem),
        }

    # Simple regular-pace baseline for comparison: mean daily regular spend * remaining days
    reg_daily_mean = float(train_df["y"].mean()) if not train_df.empty else 0.0
    baseline_rem = 0.0 if is_month_complete else max(0.0, reg_daily_mean * remaining_days_count)
    baseline_month_end = actual_to_date + baseline_rem

    merged = primary_fc.merge(daily_df[["ds", "y", "is_zero_day"]], on="ds", how="left")
    merged["y_actual"] = merged["y"]
    merged["is_future"] = merged["ds"].dt.date > as_of_date

    remaining_mask = (merged["ds"].dt.date > as_of_date) & (merged["ds"].dt.date <= month_end)
    remaining_df = merged.loc[remaining_mask]

    if is_month_complete or remaining_df.empty:
        predicted_remaining = 0.0
        rem_low = 0.0
        rem_high = 0.0
    else:
        predicted_remaining = float(remaining_df["yhat"].sum())
        rem_low = float(remaining_df["yhat_lower"].sum())
        rem_high = float(remaining_df["yhat_upper"].sum())

    reliability_level, reliability_reasons = _compute_reliability(
        active_days=active_days,
        span_days=span_days,
        max_gap_days=max_gap_days,
        curr_month_active_days=curr_month_active_days,
        has_outliers=outlier_check["has_outliers"],
        is_month_complete=is_month_complete,
    )

    return {
        "status": "ok",
        "message": "",
        "currency": clean_curr,
        "actual_to_date": actual_to_date,
        "predicted_remaining": predicted_remaining,
        "estimated_month_end": actual_to_date + predicted_remaining,
        "estimated_month_end_low": actual_to_date + rem_low,
        "estimated_month_end_high": actual_to_date + rem_high,
        "daily_history": daily_df,
        "forecast_df": merged,
        "month_start": month_start,
        "month_end": month_end,
        "as_of_date": as_of_date,
        "reliability_level": reliability_level,
        "reliability_reasons": reliability_reasons,
        "outliers": outliers,
        "unadjusted_comparison": unadjusted_comparison,
        "baseline_month_end": baseline_month_end,
        "data_summary": data_summary,
        "model_used": model_used,
    }


def backtest_forecast(
    currency: str = "INR",
    eval_days: int = 7,
    end_date: date | None = None,
) -> dict:
    """
    Evaluate Prophet out-of-sample accuracy by holding out the final `eval_days`
    of recorded history, training only on earlier dates, and comparing Prophet
    against actual spending and a simple historical daily-mean baseline.
    """
    clean_curr = (currency or "INR").strip().upper()
    txns = _load_clean_transactions(clean_curr, end_date=end_date)
    if txns.empty:
        return {"status": "insufficient_data", "message": f"No {clean_curr} records found for backtesting."}

    last_dt = end_date or txns["ds"].max().date()
    first_dt = txns["ds"].min().date()
    full_span = (last_dt - first_dt).days + 1
    if full_span < eval_days + 7:
        return {
            "status": "insufficient_data",
            "message": f"Need at least {eval_days + 7} calendar days of history for a {eval_days}-day holdout backtest (found {full_span}).",
        }

    cutoff_date = last_dt - timedelta(days=eval_days)
    train_daily = prepare_daily_series(clean_curr, end_date=cutoff_date, fill_missing_zeros=True)
    train_active = int((train_daily["y"] > 0).sum()) if not train_daily.empty else 0
    if train_active < MIN_UNIQUE_DAYS or train_daily.loc[train_daily["y"] > 0, "y"].nunique() <= 1:
        return {
            "status": "insufficient_data",
            "message": f"Training window through {cutoff_date} has only {train_active} active day(s); need >= {MIN_UNIQUE_DAYS}.",
        }

    # Build actual series over the evaluation holdout window (unseen during training)
    eval_dates = pd.date_range(start=cutoff_date + timedelta(days=1), end=last_dt, freq="D")
    all_daily = prepare_daily_series(clean_curr, end_date=last_dt, fill_missing_zeros=True)
    eval_actual_df = pd.DataFrame({"ds": eval_dates}).merge(all_daily[["ds", "y"]], on="ds", how="left")
    eval_actual_df["y"] = eval_actual_df["y"].fillna(0.0).astype(float)

    # Outlier-aware Prophet training strictly inside cutoff_date
    outlier_train = detect_exceptional_expenses(clean_curr, end_date=cutoff_date)
    if outlier_train["has_outliers"] and not outlier_train["adjusted_txns"].empty:
        adj_train = _series_from_txns(
            outlier_train["adjusted_txns"], train_daily["ds"].min(), train_daily["ds"].max()
        )
        fit_df = adj_train if int((adj_train["y"] > 0).sum()) >= 2 else train_daily[["ds", "y"]]
    else:
        fit_df = train_daily[["ds", "y"]]

    fc = _fit_prophet_predict(fit_df, eval_dates, train_active, len(train_daily))
    comp = eval_actual_df.merge(fc, on="ds", how="left")

    y_true = comp["y"].values.astype(float)
    y_pred = comp["yhat"].values.astype(float)
    baseline_daily = float(fit_df["y"].mean())
    y_base = np.full_like(y_true, fill_value=max(0.0, baseline_daily), dtype=float)

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    base_mae = float(np.mean(np.abs(y_true - y_base)))
    base_rmse = float(np.sqrt(np.mean((y_true - y_base) ** 2)))

    actual_sum = float(y_true.sum())
    pred_sum = float(y_pred.sum())
    base_sum = float(y_base.sum())

    return {
        "status": "ok",
        "currency": clean_curr,
        "train_start": first_dt,
        "cutoff_date": cutoff_date,
        "eval_end": last_dt,
        "train_active_days": train_active,
        "train_span_days": len(train_daily),
        "eval_days": eval_days,
        "actual_period_total": actual_sum,
        "prophet_period_total": pred_sum,
        "prophet_period_abs_error": abs(actual_sum - pred_sum),
        "prophet_period_pct_error": (abs(actual_sum - pred_sum) / actual_sum * 100.0) if actual_sum > 0 else None,
        "prophet_daily_mae": mae,
        "prophet_daily_rmse": rmse,
        "baseline_period_total": base_sum,
        "baseline_period_abs_error": abs(actual_sum - base_sum),
        "baseline_period_pct_error": (abs(actual_sum - base_sum) / actual_sum * 100.0) if actual_sum > 0 else None,
        "baseline_daily_mae": base_mae,
        "baseline_daily_rmse": base_rmse,
    }
