"""Product-level retail demand forecasting dashboard.

Run with: streamlit run dashboard/app.py

Upload a CSV with date, store, product, and units sold columns. The column
mapping controls below accept common alternatives. Rows may be transactions or
already-aggregated daily demand; they are aggregated to store/product/day.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)
st.set_page_config(page_title="Retail Demand Intelligence", layout="wide")

@st.cache_data(show_spinner="Reading and aggregating sales data...")
def read_sales(source: bytes | str, date_col: str, store_col: str, product_col: str, qty_col: str, source_version: str = "") -> pd.DataFrame:
    from io import BytesIO
    csv_source = BytesIO(source) if isinstance(source, bytes) else source
    needed = [date_col, store_col, product_col, qty_col]
    partials = []
    source_records = 0
    missing_values = 0
    invalid_records = 0
    exact_duplicates = 0
    for chunk in pd.read_csv(csv_source, usecols=needed, chunksize=500_000, low_memory=False):
        source_records += len(chunk)
        missing_values += int(chunk[needed].isna().sum().sum())
        exact_duplicates += int(chunk[needed].duplicated().sum())
        chunk = chunk[needed].copy()
        chunk.columns = ["date", "store", "product", "units"]
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk["units"] = pd.to_numeric(chunk["units"], errors="coerce")
        before_cleaning = len(chunk)
        chunk = chunk.dropna(subset=["date", "store", "product", "units"])
        chunk = chunk[chunk["units"] >= 0]
        invalid_records += before_cleaning - len(chunk)
        if not chunk.empty:
            chunk["date"] = chunk["date"].dt.normalize()
            partials.append(chunk.groupby(["date", "store", "product"], as_index=False, observed=True)["units"].sum())
    if not partials:
        raise ValueError("No valid rows remain. Check date and numeric unit columns.")
    # Chunked aggregation keeps transaction-level input memory bounded; only
    # observed product/date rows are retained, never the full Cartesian panel.
    df = pd.concat(partials, ignore_index=True)
    df = df.groupby(["date", "store", "product"], as_index=False, observed=True)["units"].sum()
    df["store"] = df["store"].astype("category")
    df["product"] = df["product"].astype("category")
    df["units"] = df["units"].astype("float32")
    df = df.sort_values(["store", "product", "date"])
    df.attrs.update({
        "source_records": source_records,
        "missing_values": missing_values,
        "invalid_records": invalid_records,
        "exact_duplicates": exact_duplicates,
    })
    return df

@st.cache_data(show_spinner="Building historical features and comparing models...")
def fit_and_score(data: pd.DataFrame):
    x = data.copy()
    keys = ["store", "product"]
    g = x.groupby(keys, sort=False, observed=True).units
    for lag in (1, 7, 14, 28):
        x[f"lag_{lag}"] = g.shift(lag)
    x["roll7"] = x.groupby(keys, sort=False, observed=True).units.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    x["roll28"] = x.groupby(keys, sort=False, observed=True).units.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    # Include only products with at least 14 observed daily points for training;
    # short histories remain forecastable by the transparent recent-average fallback.
    prior_rows = x.groupby(keys, sort=False, observed=True).cumcount()
    x["dow"] = x.date.dt.dayofweek
    x["month"] = x.date.dt.month
    x["day"] = x.date.dt.day
    x["is_weekend"] = (x.dow >= 5).astype(int)
    x["trend"] = x["roll7"] - x["roll28"]
    x["lag_7"] = x["lag_7"].fillna(x["roll7"])
    x["lag_14"] = x["lag_14"].fillna(x["roll7"])
    x["lag_28"] = x["lag_28"].fillna(x["roll28"])
    cols = ["lag_1", "lag_7", "lag_14", "lag_28", "roll7", "roll28", "trend", "dow", "month", "day", "is_weekend"]
    # Add store/product identity as stable ordinal categories. IDs are feature labels,
    # not quantities; tree splits provide a practical global model without one-hot expansion.
    x["store_code"] = pd.Categorical(x["store"]).codes
    x["product_code"] = pd.Categorical(x["product"]).codes
    cols += ["store_code", "product_code"]
    model_rows = x[(prior_rows >= 14) & x.lag_1.notna()].copy()
    if len(model_rows) < 50:
        raise ValueError("Not enough usable history to train. Need at least 50 rows with product-store history.")
    cutoff = model_rows.date.quantile(.8)
    train = model_rows[model_rows.date < cutoff]
    test = model_rows[model_rows.date >= cutoff]
    if len(train) < 20 or test.empty:
        raise ValueError("Could not make a chronological 80/20 split. Add more dates to the CSV.")
    models = {
        "Recent 7-day average": None,
        "Random Forest": RandomForestRegressor(n_estimators=60, max_depth=18, min_samples_leaf=3, max_features=.8, n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=.08, l2_regularization=1, random_state=42),
    }
    # Bound compute and memory use for the multi-million-row project dataset.
    # Sampling is only for fitting and evaluation; the forecast still covers all eligible products.
    if len(train) > 100_000:
        train = train.sample(n=100_000, random_state=42)
    if len(test) > 30_000:
        test = test.sample(n=30_000, random_state=42)
    rows, fitted = [], {}
    for name, model in models.items():
        if model is None:
            pred = test.roll7.fillna(test.lag_1).clip(lower=0).to_numpy()
        else:
            model.fit(train[cols], train.units)
            pred = np.maximum(0, model.predict(test[cols]))
            fitted[name] = model
        rows.append({"Model":name,"MAE":mean_absolute_error(test.units,pred),"RMSE":mean_squared_error(test.units,pred)**.5,"R2":r2_score(test.units,pred)})
    metrics = pd.DataFrame(rows).sort_values("MAE")
    metrics.attrs.update({
        "train_rows": len(train),
        "test_rows": len(test),
        "test_start": test.date.min(),
        "test_end": test.date.max(),
    })
    # Keep holdout scores honest, then refit the MAE winner on all available
    # pre-forecast rows before using it for tomorrow's predictions.
    winner = metrics.iloc[0]["Model"]
    holdout = test[["date", "store", "product", "units"]].copy()
    if winner in fitted:
        holdout["predicted_quantity"] = np.maximum(0, fitted[winner].predict(test[cols]))
    else:
        holdout["predicted_quantity"] = test.roll7.fillna(test.lag_1).clip(lower=0).to_numpy()
    holdout["store"] = holdout["store"].astype(str)
    holdout["product"] = holdout["product"].astype(str)
    if winner in fitted:
        final_model = models[winner]
        all_fit_rows = model_rows
        if len(all_fit_rows) > 100_000:
            all_fit_rows = all_fit_rows.sample(n=100_000, random_state=43)
        final_model.fit(all_fit_rows[cols], all_fit_rows.units)
        fitted[winner] = final_model
    import joblib
    artifact_path = Path(__file__).resolve().parents[1] / "models" / "product_demand_model.joblib"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": fitted.get(winner),
        "strategy": "estimator" if winner in fitted else "recent_average",
        "features": cols,
        "model_name": winner,
        "metrics": metrics.to_dict(orient="records"),
        "store_categories": [str(v) for v in x["store"].cat.categories],
        "product_categories": [str(v) for v in x["product"].cat.categories],
    }, artifact_path)
    return metrics, fitted, cols, holdout


from dashboard_ui import render_dashboard
render_dashboard(read_sales, fit_and_score)
