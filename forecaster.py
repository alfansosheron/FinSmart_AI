"""
forecaster.py - Prophet Month-End Spending Forecaster for FinSmart AI
Aggregates daily expenses for a single currency, validates data sufficiency,
fits a Prophet model, and forecasts spending through the end of the current month.
"""

from datetime import date
import calendar
import logging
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


def prepare_daily_series(currency: str) -> pd.DataFrame:
    clean_curr = (currency or "INR").strip().upper()
    df = database.get_all_expenses(currency=clean_curr)

    if df.empty:
        return pd.DataFrame(columns=["ds", "y"])

    working = df.copy()
    working["parsed_date"] = pd.to_datetime(working["expense_date"], errors="coerce")
    working["amount_num"] = pd.to_numeric(working["amount"], errors="coerce")
    working = working.dropna(subset=["parsed_date", "amount_num"])
    working = working[working["amount_num"] > 0]

    if working.empty:
        return pd.DataFrame(columns=["ds", "y"])

    working["ds"] = working["parsed_date"].dt.normalize()
    daily = (
        working.groupby("ds", as_index=False)["amount_num"]
        .sum()
        .rename(columns={"amount_num": "y"})
        .sort_values("ds")
        .reset_index(drop=True)
    )
    daily["y"] = daily["y"].astype(float)
    return daily


def forecast_month_end_spending(currency: str = "INR", ref_date: date | None = None) -> dict:
    clean_curr = (currency or "INR").strip().upper()
    month_start, as_of_date, month_end = get_month_bounds(ref_date)
    daily_df = prepare_daily_series(clean_curr)

    if daily_df.empty:
        actual_to_date = 0.0
    else:
        mask_mtd = (daily_df["ds"].dt.date >= month_start) & (daily_df["ds"].dt.date <= as_of_date)
        actual_to_date = float(daily_df.loc[mask_mtd, "y"].sum())

    unique_days = len(daily_df)
    if unique_days < MIN_UNIQUE_DAYS:
        return {
            "status": "insufficient_data",
            "message": (
                f"Need at least {MIN_UNIQUE_DAYS} days with recorded {clean_curr} transactions "
                f"to generate a reliable Prophet forecast (currently {unique_days} day(s) found)."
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
        }

    if daily_df["y"].nunique() <= 1:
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
        }

    start_ds = min(daily_df["ds"].min().date(), month_start)
    end_ds = max(month_end, daily_df["ds"].max().date())
    full_dates = pd.date_range(start=start_ds, end=end_ds, freq="D")

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=unique_days >= 10,
        yearly_seasonality=False,
        interval_width=0.80,
    )
    model.fit(daily_df[["ds", "y"]])

    future_frame = pd.DataFrame({"ds": full_dates})
    raw_forecast = model.predict(future_frame)

    merged = raw_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].merge(
        daily_df, on="ds", how="left"
    )
    merged["y_actual"] = merged["y"]
    merged["is_future"] = merged["ds"].dt.date > as_of_date

    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        merged[col] = merged[col].clip(lower=0.0)

    remaining_mask = (merged["ds"].dt.date > as_of_date) & (merged["ds"].dt.date <= month_end)
    remaining_df = merged.loc[remaining_mask]

    if remaining_df.empty:
        predicted_remaining = 0.0
        rem_low = 0.0
        rem_high = 0.0
    else:
        predicted_remaining = float(remaining_df["yhat"].sum())
        rem_low = float(remaining_df["yhat_lower"].sum())
        rem_high = float(remaining_df["yhat_upper"].sum())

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
    }