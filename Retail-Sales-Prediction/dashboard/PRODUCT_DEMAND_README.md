# Product demand dashboard

The dashboard reads `data/processed/cleaned_sales.csv` automatically when that file exists. It supports a CSV upload as an override. CSV rows are processed in 500,000-row chunks and aggregated to observed date/store/product totals, avoiding a full product-by-calendar expansion.

## Run

From the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

The cleaned file in this project has columns `date`, `item_id`, `quantity`, and `store_id`; the dashboard maps those automatically. Upload CSVs can map different column names through the sidebar.

The app compares a trailing-average baseline, Random Forest, and histogram gradient boosting with a chronological holdout. Training and evaluation are capped at 100,000 and 30,000 sampled rows; the selected ML model is refit on up to 100,000 historical rows for forecasting. The selected model, category mappings, and metrics are saved to `models/product_demand_model.joblib`. Products with fewer than 14 observed rows use the recent-average fallback.

Safety stock is an estimate: z-score × recent observed-demand standard deviation × square root of lead time. The assumptions are independent daily demand and stable variability. Suggested lead-time stock is a planning estimate; it does not subtract inventory already on hand.

Missing product/date rows are not automatically treated as zero sales. If the source omits dates with no sales, lag, average, and variability features use observed rows. The app reports calendar coverage so this assumption is visible.

The dashboard interface is in `dashboard/dashboard_ui.py`; `dashboard/app.py` contains the existing data preparation and ML comparison pipeline. The UI includes all-store or single-store forecasts, searchable product selection, an animated retail SVG header, demand charts, product analysis, holdout actual-versus-predicted charts, demand-based inventory signals, data-quality checks, and full-scope forecast downloads. It does not invent reorder quantities or safety stock when stock and lead-time data are unavailable.

