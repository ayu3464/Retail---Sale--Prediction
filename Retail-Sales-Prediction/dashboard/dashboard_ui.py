"""Retail-first Streamlit presentation layer for the forecasting pipeline."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def inject_theme() -> None:
    st.markdown("""
    <style>
    :root { --ink:#edf4ff; --muted:#91a4c2; --panel:#111c30; --line:#22324d; --teal:#35d0ba; --blue:#61a8ff; }
    .stApp { background: radial-gradient(ellipse at 84% 0%, #162a43 0%, #0a1220 42%, #080e19 100%); color:var(--ink); }
    [data-testid="stAppViewContainer"] { background:transparent; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#101c30,#0c1524); border-right:1px solid #1b2b42; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#bdcbe0; }
    .block-container { max-width:1540px; padding-top:1.5rem; padding-bottom:3rem; }
    h1,h2,h3 { color:#f3f7ff; letter-spacing:-.025em; }
    .hero { position:relative; overflow:hidden; border:1px solid #293d59; border-radius:24px; padding:28px 34px; margin:0 0 24px; background:linear-gradient(115deg,rgba(21,42,65,.96),rgba(15,28,47,.94) 55%,rgba(16,45,57,.9)); box-shadow:0 18px 50px rgba(0,0,0,.22); }
    .hero-title { margin:0; font-size:2.2rem; font-weight:750; color:#f4f8ff; }
    .hero-sub { margin:.4rem 0 0; color:#a9bad1; font-size:1.04rem; }
    .hero-kicker { color:#5be0cb; text-transform:uppercase; letter-spacing:.18em; font-size:.7rem; font-weight:700; margin-bottom:8px; }
    .hero-art { position:absolute; right:18px; top:4px; width:min(36%,390px); height:175px; opacity:.94; }
    .float-a { animation:floatA 5s ease-in-out infinite; transform-origin:center; }
    .float-b { animation:floatB 6s ease-in-out infinite; transform-origin:center; }
    .glow { animation:glow 3.8s ease-in-out infinite; }
    @keyframes floatA { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-7px)} }
    @keyframes floatB { 0%,100%{transform:translateY(0)} 50%{transform:translateY(6px)} }
    @keyframes glow { 0%,100%{opacity:.45} 50%{opacity:.95} }
    [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(20,34,55,.97),rgba(15,26,43,.97)); border:1px solid #263955; border-radius:17px; padding:16px 18px; box-shadow:0 8px 24px rgba(0,0,0,.16); min-height:118px; }
    [data-testid="stMetricLabel"] p { color:#9cb0ca !important; font-size:.82rem; }
    [data-testid="stMetricValue"] { color:#f1f6ff !important; font-weight:720; }
    [data-testid="stMetricDelta"] { color:#5be0cb !important; }
    .section-label { color:#6fdccc; text-transform:uppercase; letter-spacing:.15em; font-size:.72rem; font-weight:750; margin:.2rem 0 .45rem; }
    .subtle { color:#9cafc8; font-size:.9rem; }
    .status-pill { display:inline-block; padding:4px 10px; border-radius:20px; background:rgba(53,208,186,.12); color:#6be0ce; border:1px solid rgba(53,208,186,.24); font-size:.76rem; }
    div[data-testid="stDataFrame"] { border:1px solid #263955; border-radius:14px; overflow:hidden; }
    div[data-testid="stPlotlyChart"] { border:1px solid #1d2d45; border-radius:16px; padding:6px; background:rgba(12,22,37,.55); }
    .stButton > button[kind="primaryFormSubmit"], .stFormSubmitButton > button { background:linear-gradient(100deg,#18a994,#2dc9b4); color:#06201e; font-weight:750; border:0; border-radius:10px; min-height:44px; width:100%; }
    .stButton > button:hover, .stFormSubmitButton > button:hover { background:linear-gradient(100deg,#30cbb5,#5ae0cb); color:#06201e; border:0; }
    [data-testid="stAlert"] { border-radius:12px; }
    @media(max-width:800px) { .hero {padding:23px 22px;} .hero-title {font-size:1.7rem;} .hero-art {opacity:.22;width:55%;} }
    @media(prefers-reduced-motion:reduce) { .float-a,.float-b,.glow {animation:none;} }
    </style>
    """, unsafe_allow_html=True)


def hero() -> None:
    st.markdown("""
    <section class="hero">
      <div class="hero-kicker">Retail analytics / demand planning</div>
      <h1 class="hero-title">Retail Demand Forecasting</h1>
      <p class="hero-sub">ML-Powered Demand &amp; Inventory Intelligence</p>
      <svg class="hero-art" viewBox="0 0 390 175" role="img" aria-label="Animated retail shelf and demand chart illustration">
        <defs><linearGradient id="cart" x1="0" x2="1"><stop stop-color="#38d4bd"/><stop offset="1" stop-color="#5daeff"/></linearGradient></defs>
        <circle class="glow" cx="300" cy="78" r="64" fill="#33cfb6" opacity=".12"/>
        <g class="float-a" stroke="#42617e" stroke-width="3" fill="none"><path d="M186 49h147M186 91h147M186 133h147"/><path d="M195 42v98M324 42v98"/></g>
        <g class="float-b" stroke="none"><rect x="204" y="27" width="22" height="22" rx="5" fill="#4ccfb9"/><rect x="234" y="35" width="20" height="14" rx="4" fill="#e3a65e"/><rect x="263" y="23" width="18" height="26" rx="5" fill="#739bf4"/><rect x="290" y="32" width="25" height="17" rx="5" fill="#df788b"/><rect x="209" y="66" width="28" height="25" rx="5" fill="#829ee7"/><rect x="246" y="73" width="18" height="18" rx="5" fill="#e4a95d"/><rect x="274" y="62" width="25" height="29" rx="5" fill="#43c4ad"/><rect x="306" y="70" width="16" height="21" rx="4" fill="#df788b"/><rect x="204" y="111" width="19" height="22" rx="5" fill="#e4a95d"/><rect x="232" y="105" width="25" height="28" rx="5" fill="#df788b"/><rect x="268" y="113" width="18" height="20" rx="5" fill="#739bf4"/><rect x="296" y="103" width="25" height="30" rx="5" fill="#43c4ad"/></g>
        <g class="float-a" fill="none" stroke="url(#cart)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"><path d="M28 50h18l16 61h68l16-45H54"/><path d="M68 78h70M73 94h59"/><circle cx="75" cy="126" r="7"/><circle cx="119" cy="126" r="7"/><path d="M86 40l8-13 10 13 10-18 11 18" opacity=".8"/></g>
        <path class="glow" d="M26 151h138" stroke="#34526c" stroke-width="2" stroke-dasharray="5 7"/>
      </svg>
    </section>
    """, unsafe_allow_html=True)


def build_forecast(data: pd.DataFrame, metrics: pd.DataFrame, fitted: dict, features: list[str], store_choice: str, product_choice: str, forecast_day: date) -> pd.DataFrame:
    """Build one forecast row per eligible store/product using the selected model."""
    latest = data["date"].max()
    history = data if store_choice == "All Stores" else data[data["store"].astype(str) == store_choice]
    history = history.copy().sort_values(["store", "product", "date"])
    keys = ["store", "product"]
    groups = history.groupby(keys, sort=False, observed=True)
    for lag in (1, 7, 14, 28):
        history[f"lag_{lag}"] = groups["units"].shift(lag)
    last_rows = history.groupby(keys, sort=False, observed=True).tail(1).set_index(keys)
    counts = groups.size()
    tail28 = history.groupby(keys, sort=False, observed=True).tail(28)
    tail7 = tail28.groupby(keys, sort=False, observed=True).tail(7)
    avg7 = tail7.groupby(keys, sort=False, observed=True)["units"].mean()
    avg28 = tail28.groupby(keys, sort=False, observed=True)["units"].mean()
    sigma28 = tail28.groupby(keys, sort=False, observed=True)["units"].std(ddof=1)
    last_rows["history_rows"] = counts.reindex(last_rows.index).to_numpy()
    last_rows["recent_average_7d"] = avg7.reindex(last_rows.index).to_numpy()
    last_rows["recent_average_28d"] = avg28.reindex(last_rows.index).to_numpy()
    last_rows["sigma28"] = sigma28.reindex(last_rows.index).fillna(0).to_numpy()
    # Limit the result to pairs with a sale in the last 90 calendar days.
    last_rows = last_rows[last_rows["date"] >= latest - pd.Timedelta(days=89)].copy()
    if product_choice != "All Products":
        last_rows = last_rows[last_rows.index.get_level_values("product").astype(str) == product_choice]
    if last_rows.empty:
        return pd.DataFrame(columns=["store_id","product_id","forecast_date","predicted_quantity","recent_average_demand","demand_trend","forecast_status","history_rows"])

    avg7 = last_rows["recent_average_7d"]
    avg28 = last_rows["recent_average_28d"]
    trend_up = avg7 > avg28 * 1.05
    trend_down = avg7 < avg28 * .95
    trend = np.select([trend_up, trend_down], ["Increasing", "Decreasing"], default="Stable")
    target = pd.Timestamp(forecast_day)
    model_input = pd.DataFrame(index=last_rows.index)
    for lag in (1, 7, 14, 28):
        filler = avg28 if lag == 28 else avg7
        model_input[f"lag_{lag}"] = last_rows[f"lag_{lag}"].fillna(filler)
    model_input["roll7"] = avg7
    model_input["roll28"] = avg28
    model_input["trend"] = avg7 - avg28
    model_input["dow"] = target.dayofweek
    model_input["month"] = target.month
    model_input["day"] = target.day
    model_input["is_weekend"] = int(target.dayofweek >= 5)
    store_codes = {str(v): i for i, v in enumerate(data["store"].cat.categories)}
    product_codes = {str(v): i for i, v in enumerate(data["product"].cat.categories)}
    store_values = last_rows.index.get_level_values("store").astype(str)
    product_values = last_rows.index.get_level_values("product").astype(str)
    model_input["store_code"] = [store_codes[v] for v in store_values]
    model_input["product_code"] = [product_codes[v] for v in product_values]

    chosen_name = metrics.iloc[0]["Model"]
    model = fitted.get(chosen_name)
    eligible = last_rows["history_rows"] >= 14
    quantity = avg7.clip(lower=0).astype("float64").to_numpy(copy=True)
    if model is not None and eligible.any():
        quantity[np.asarray(eligible)] = np.maximum(0, model.predict(model_input.loc[eligible, features]))
    result = pd.DataFrame({
        "store_id": store_values,
        "product_id": product_values,
        "forecast_date": target.date().isoformat(),
        "predicted_quantity": quantity,
        "recent_average_demand": avg7.to_numpy(),
        "demand_trend": trend,
        "forecast_status": np.where(eligible, "ML forecast" if model is not None else f"{chosen_name} forecast", "Limited history - average fallback"),
        "history_rows": last_rows["history_rows"].to_numpy(),
        "recent_demand_std_dev": last_rows["sigma28"].to_numpy(),
    })
    return result.sort_values("predicted_quantity", ascending=False, ignore_index=True)


def render_dashboard(read_sales: Callable, fit_and_score: Callable) -> None:
    inject_theme()
    hero()
    app_path = Path(__file__).resolve().parents[1]
    default_data = app_path / "data" / "processed" / "cleaned_sales.csv"

    with st.sidebar:
        st.markdown("### RETAIL INTELLIGENCE")
        uploaded = st.file_uploader("Upload sales CSV", type=["csv"], help="Required fields: date, store, product, and units sold.")
        if uploaded is None and not default_data.exists():
            st.info("Upload a sales CSV to begin.")
            st.stop()
        source = uploaded.getvalue() if uploaded is not None else str(default_data)
        source_token = (getattr(uploaded, "file_id", None) or f"{uploaded.name}:{uploaded.size}") if uploaded is not None else f"{default_data}:{default_data.stat().st_size}:{default_data.stat().st_mtime_ns}"
        from io import BytesIO
        header_source = BytesIO(source) if isinstance(source, bytes) else source
        try:
            columns = list(pd.read_csv(header_source, nrows=0).columns)
            if not columns:
                st.error("The CSV has no column headers.")
                st.stop()
        except Exception as exc:
            st.error(f"Could not read CSV headers: {exc}")
            st.stop()

        def guess(options: set[str]) -> str:
            return next((c for c in columns if c.lower().strip() in options), columns[0])

        with st.expander("Map your CSV columns", expanded=uploaded is not None):
            date_col = st.selectbox("Date", columns, index=columns.index(guess({"date","datetime","day"})))
            store_col = st.selectbox("Store ID", columns, index=columns.index(guess({"store","store_id","shop_id"})))
            product_col = st.selectbox("Product ID", columns, index=columns.index(guess({"product","product_id","item_id","sku"})))
            quantity_col = st.selectbox("Units / quantity", columns, index=columns.index(guess({"units","unit_sales","quantity","qty","sales"})))

        try:
            data = read_sales(source, date_col, store_col, product_col, quantity_col, source_token)
        except Exception as exc:
            st.error(f"CSV validation failed: {exc}")
            st.stop()
        latest = data["date"].max()
        earliest = data["date"].min()
        store_lookup = {str(v): v for v in data["store"].cat.categories}
        store_options = ["All Stores"] + sorted(store_lookup)
        default_start = max(earliest.date(), (latest - pd.Timedelta(days=89)).date())
        default_end = latest.date()
        with st.form("forecast_filters", border=False):
            st.markdown("#### Forecast controls")
            store_choice = st.selectbox("Store", store_options)
            if store_choice == "All Stores":
                active_rows = data[data["date"] >= latest - pd.Timedelta(days=89)]
                product_values = sorted(active_rows["product"].astype(str).unique())
            else:
                selected_store = store_lookup[store_choice]
                active_rows = data[(data["store"] == selected_store) & (data["date"] >= latest - pd.Timedelta(days=89))]
                product_values = sorted(active_rows["product"].astype(str).unique())
            product_choice = st.selectbox("Product (search by typing)", ["All Products"] + product_values)
            forecast_day = st.date_input("Forecast date", value=(latest + pd.Timedelta(days=1)).date(), min_value=(latest + pd.Timedelta(days=1)).date(), max_value=(latest + pd.Timedelta(days=30)).date())
            history_range = st.date_input("Historical analysis range", value=(default_start, default_end), min_value=earliest.date(), max_value=latest.date())
            submitted = st.form_submit_button("Generate forecast", type="primary", width="stretch")
        navigation = st.radio("Navigate", ["Overview", "Product analysis", "Inventory intelligence", "Model & data"], label_visibility="collapsed")

    filter_signature = (source_token, store_choice, product_choice, forecast_day.isoformat(), tuple(d.isoformat() for d in history_range) if isinstance(history_range, tuple) else history_range.isoformat())
    if submitted:
        st.session_state["active_forecast_signature"] = filter_signature
    if st.session_state.get("active_forecast_signature") != filter_signature:
        st.info("Choose filters in the sidebar, then select **Generate forecast** to update the dashboard.")
        st.stop()

    try:
        metrics, fitted, feature_cols, holdout = fit_and_score(data)
        forecast = build_forecast(data, metrics, fitted, feature_cols, store_choice, product_choice, forecast_day)
    except Exception as exc:
        st.error(f"Forecast could not be generated: {exc}")
        st.stop()
    if forecast.empty:
        st.warning("No eligible product/store pairs were found. The dashboard forecasts pairs with a sale in the most recent 90 days.")
        st.stop()

    if len(history_range) == 2:
        history_start, history_end = history_range
    else:
        history_start = history_end = history_range

    total = float(forecast["predicted_quantity"].sum())
    product_count = int(forecast["product_id"].nunique())
    avg_demand = float(forecast["predicted_quantity"].mean())
    highest = forecast.iloc[0]
    model_name = metrics.iloc[0]["Model"]
    test_size = metrics.attrs.get("test_rows", 0)

    if navigation == "Overview":
        st.markdown('<div class="section-label">Forecast snapshot</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total predicted demand", f"{total:,.1f}", help="Sum of model forecasts for the selected store/product scope.")
        c2.metric("Products forecasted", f"{product_count:,}")
        c3.metric("Average demand per product/store", f"{avg_demand:,.2f}")
        c4.metric("Highest-demand product", str(highest["product_id"]), f"{highest['predicted_quantity']:,.1f} units - Store {highest['store_id']}")
        left,right = st.columns([1.25,1])
        with left:
            st.subheader("Demand forecast by product")
            top_n = st.select_slider("Products to show", options=[10,20,50,100], value=20)
            plot_data = forecast.head(min(top_n, len(forecast))).copy()
            plot_data["label"] = plot_data["product_id"] + "  /  Store " + plot_data["store_id"]
            fig = px.bar(plot_data.sort_values("predicted_quantity"), x="predicted_quantity", y="label", orientation="h", color="predicted_quantity", color_continuous_scale=["#234867","#2aa995","#73e2ce"], hover_data={"store_id":True,"product_id":True,"forecast_date":True,"demand_trend":True,"predicted_quantity":":.2f"}, labels={"predicted_quantity":"Expected quantity","label":"Product / Store"})
            fig.update_layout(template="plotly_dark", height=max(430, len(plot_data)*25), margin=dict(l=8,r=14,t=25,b=15), coloraxis_showscale=False, yaxis={"categoryorder":"total ascending"}, paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar":True,"displaylogo":False})
        with right:
            st.subheader("Forecast table")
            search = st.text_input("Filter visible rows", placeholder="Search store or product ID")
            table = forecast.copy()
            if search:
                mask = table["store_id"].str.contains(search, case=False) | table["product_id"].str.contains(search, case=False)
                table = table[mask]
            st.dataframe(table.rename(columns={"store_id":"Store ID","product_id":"Product ID","forecast_date":"Forecast date","predicted_quantity":"Predicted quantity","recent_average_demand":"Recent average demand","demand_trend":"Demand trend","forecast_status":"Forecast status","history_rows":"History rows"}), width="stretch", hide_index=True, height=550)
        st.download_button("Download complete forecast CSV", forecast.to_csv(index=False).encode("utf-8"), file_name=f"retail_forecast_{forecast_day}.csv", mime="text/csv", type="primary")
        st.caption("The download includes every forecast row in the current store/product filter. The chart limit and visible table search do not reduce the download.")

    elif navigation == "Product analysis":
        product_options = sorted(forecast["product_id"].unique())
        selected_product = product_choice if product_choice != "All Products" else st.selectbox("Select a product to analyze", product_options)
        product_raw = next(v for v in data["product"].cat.categories if str(v) == selected_product)
        product_history = data[data["product"] == product_raw]
        if store_choice != "All Stores":
            product_history = product_history[product_history["store"].astype(str) == store_choice]
        actual_range = product_history[(product_history["date"].dt.date >= history_start) & (product_history["date"].dt.date <= history_end)]
        selected_forecast = forecast[forecast["product_id"] == selected_product]
        forecast_total = float(selected_forecast["predicted_quantity"].sum())
        latest_actual = data["date"].max()
        all_daily = product_history.groupby("date", observed=True)["units"].sum().sort_index()
        trend_cols = st.columns(3)
        for col,days in zip(trend_cols,[7,30,90]):
            start = latest_actual - pd.Timedelta(days=days-1)
            avg = float(all_daily[all_daily.index >= start].sum() / days)
            col.metric(f"{days}-day average sales", f"{avg:,.2f} / day")
        st.metric("Predicted demand", f"{forecast_total:,.2f} units", f"{selected_forecast['demand_trend'].iloc[0]} demand trend")
        daily = actual_range.groupby("date", observed=True)["units"].sum().sort_index()
        if len(daily):
            full_days = pd.date_range(history_start, history_end, freq="D")
            daily = daily.reindex(full_days, fill_value=0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily.index,y=daily.values,name="Actual historical sales",mode="lines",line=dict(color="#69aaff",width=2),fill="tozeroy",fillcolor="rgba(75,150,245,.10)"))
        fig.add_trace(go.Scatter(x=[pd.Timestamp(forecast_day)],y=[forecast_total],name="ML demand forecast",mode="markers",marker=dict(size=13,color="#46ddc3",symbol="diamond")))
        fig.add_vline(x=latest_actual + pd.Timedelta(hours=12),line_dash="dash",line_color="#60748e",annotation_text="Forecast period")
        fig.update_layout(template="plotly_dark",title=f"Actual sales and forecast - Product {selected_product}",xaxis_title="Date",yaxis_title="Quantity",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",legend=dict(orientation="h",y=1.08))
        st.plotly_chart(fig,width="stretch")
        hold = holdout[holdout["product"].astype(str) == selected_product]
        if store_choice != "All Stores":
            hold = hold[hold["store"].astype(str) == store_choice]
        if not hold.empty:
            hold = hold.groupby("date",observed=True)[["units","predicted_quantity"]].sum().sort_index()
            compare = go.Figure()
            compare.add_trace(go.Scatter(x=hold.index,y=hold.units,name="Actual holdout",mode="lines+markers",line=dict(color="#69aaff")))
            compare.add_trace(go.Scatter(x=hold.index,y=hold.predicted_quantity,name="Model prediction",mode="lines+markers",line=dict(color="#46ddc3",dash="dash")))
            compare.update_layout(template="plotly_dark",title="Actual vs model prediction - chronological test period",xaxis_title="Test date",yaxis_title="Quantity",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(compare,width="stretch")
        st.caption("Daily trend averages count dates with no recorded sales as zero inside the selected calendar window. Availability and stockout history are not present, so a zero row cannot be distinguished from an out-of-stock day.")

    elif navigation == "Inventory intelligence":
        q90 = forecast["predicted_quantity"].quantile(.90)
        q10 = forecast["predicted_quantity"].quantile(.10)
        high = forecast[forecast["predicted_quantity"] >= q90]
        low = forecast[forecast["predicted_quantity"] <= q10]
        increasing = forecast[forecast["demand_trend"] == "Increasing"]
        decreasing = forecast[forecast["demand_trend"] == "Decreasing"]
        unusual = forecast[(forecast["recent_demand_std_dev"] > 2 * (forecast["recent_average_demand"].abs() + .01)) & (forecast["history_rows"] >= 14)]
        attention = forecast[(forecast["demand_trend"] == "Increasing") & (forecast["predicted_quantity"] >= q90)]
        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Increasing demand",f"{len(increasing):,}")
        m2.metric("Decreasing demand",f"{len(decreasing):,}")
        m3.metric("High-demand group",f"{len(high):,}","Top forecast decile")
        m4.metric("Low-demand group",f"{len(low):,}","Bottom forecast decile")
        m5.metric("Planning attention",f"{len(attention):,}","High demand + increasing trend")
        st.subheader("Inventory planning signals")
        st.info("This dataset has no on-hand inventory, supplier lead time, or replenishment data. The dashboard shows demand signals only; it does not invent safety stock, reorder points, or order quantities.")
        left,right = st.columns(2)
        with left:
            st.markdown("**High-demand products**")
            st.dataframe(high.head(20),width="stretch",hide_index=True)
            st.markdown("**Rapid demand changes**")
            st.dataframe(unusual.head(20),width="stretch",hide_index=True)
        with right:
            st.markdown("**Falling demand**")
            st.dataframe(decreasing.head(20),width="stretch",hide_index=True)
            st.markdown("**Planning attention**")
            st.dataframe(attention.head(20),width="stretch",hide_index=True)
        stores = forecast.groupby("store_id",observed=True)["predicted_quantity"].sum().sort_values(ascending=False)
        store_fig = px.bar(stores.reset_index(),x="store_id",y="predicted_quantity",color="predicted_quantity",color_continuous_scale=["#234867","#37cbb4"],title="Expected demand by store",labels={"store_id":"Store","predicted_quantity":"Forecast quantity"})
        store_fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",coloraxis_showscale=False)
        st.plotly_chart(store_fig,width="stretch")
        st.caption(f"Unusual-change flag compares recent-average demand with the model forecast; it is a screening signal, not a statistical anomaly diagnosis. {len(decreasing):,} products show a decreasing recent trend.")

    else:
        st.subheader("Model performance")
        chosen = metrics.iloc[0]
        p1,p2,p3,p4 = st.columns(4)
        p1.metric("Selected model",str(chosen["Model"]))
        p2.metric("MAE",f"{chosen['MAE']:.3f}",help="Mean absolute error, in quantity units.")
        p3.metric("RMSE",f"{chosen['RMSE']:.3f}",help="Root mean squared error, in quantity units.")
        p4.metric("R2 score",f"{chosen['R2']:.3f}")
        meta = metrics.attrs
        st.write(f"Chronological holdout: **{meta.get('test_rows',0):,}** sampled rows, **{pd.Timestamp(meta.get('test_start')).date()}** to **{pd.Timestamp(meta.get('test_end')).date()}**. Lowest MAE selects the forecast model.")
        st.subheader("Model comparison")
        metrics_display = metrics.copy()
        metrics_display.attrs = {}
        styled = metrics_display.style.format({"MAE":"{:.3f}","RMSE":"{:.3f}","R2":"{:.3f}"}).highlight_min(subset=["MAE"],color="#17594f")
        st.dataframe(styled,width="stretch",hide_index=True)
        st.subheader("Data quality")
        quality = pd.DataFrame({
            "Measure":["Uploaded/source records","Aggregated observed rows","Date range","Stores","Unique products","Store-product pairs","Missing selected-field values","Invalid rows removed","Exact duplicate rows detected within chunks","Pairs with fewer than 14 observed rows"],
            "Value":[f"{data.attrs.get('source_records',len(data)):,}",f"{len(data):,}",f"{earliest.date()} to {latest.date()}",f"{data['store'].nunique():,}",f"{data['product'].nunique():,}",f"{data.groupby(['store','product'],observed=True).ngroups:,}",f"{data.attrs.get('missing_values',0):,}",f"{data.attrs.get('invalid_records',0):,}",f"{data.attrs.get('exact_duplicates',0):,}",f"{int((data.groupby(['store','product'],observed=True).size()<14).sum()):,}"]})
        st.dataframe(quality,width="stretch",hide_index=True)
        spans = data.groupby(["store","product"],observed=True)["date"].agg(first="min",last="max")
        calendar_coverage = len(data) / max(1,int((spans["last"] - spans["first"]).dt.days.add(1).sum()))
        st.metric("Observed rows / dates in pair spans",f"{calendar_coverage:.1%}")
        if calendar_coverage < .9:
            st.warning("Many product/store dates have no rows. Calendar charts count missing dates as zero sales; model lags use previous observed rows. The source has no availability or stockout flags to explain missing dates.")

        st.subheader("Business insights")
        top3 = forecast.head(3)
        st.write("Highest forecast products: " + ", ".join(f"{r.product_id} (Store {r.store_id}: {r.predicted_quantity:.1f})" for r in top3.itertuples()))
        decreasing_count = int((forecast["demand_trend"] == "Decreasing").sum())
        st.write(f"{decreasing_count:,} forecast rows show decreasing observed demand. {int((forecast['history_rows']<14).sum()):,} active store-product pairs use limited-history fallback.")
        st.write("Store demand ranking and product attention signals above are calculated from the selected model forecasts and uploaded sales history.")

