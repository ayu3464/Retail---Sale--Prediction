# 📊 Retail Demand Forecasting & Inventory Intelligence

A machine learning-based retail demand forecasting project that analyzes historical sales data and predicts future product demand across multiple stores. The project combines data preprocessing, exploratory data analysis, feature engineering, machine learning, and an interactive Streamlit dashboard to support data-driven retail decisions.

## 🎯 Project Objective

The main objective of this project is to forecast product demand using historical retail sales data and provide useful insights into sales patterns, product performance, and store-level demand.

It aims to help retailers:
- Forecast future product demand.
- Understand product and store performance.
- Analyze historical sales trends.
- Identify high-demand and low-demand products.
- Support better inventory and business planning.

## ✨ Key Features

- 📈 Historical Sales Analysis
- 🔍 Exploratory Data Analysis (EDA)
- 🧹 Data Cleaning & Preprocessing
- 🛒 Product-Level Demand Forecasting
- 🏬 Store-Level Analysis
- 🤖 Machine Learning-Based Predictions
- 📊 Interactive Streamlit Dashboard
- 📉 Demand Trend Analysis
- 📋 Forecast Results Table
- 📥 Downloadable Forecast Reports
- 📌 Business Insights & Analytics

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[Raw Retail Sales Data] --> B[Data Cleaning & Preprocessing]
    B --> C[Exploratory Data Analysis]
    C --> D[Daily Demand Aggregation]
    D --> E[Feature Engineering]
    E --> F[Model Training]
    F --> G[Model Evaluation]
    G --> H[Demand Forecasting]
    H --> I[Interactive Streamlit Dashboard]
    I --> J[Business Insights & Forecast Export]
```

## 🧠 Machine Learning Approach

The project uses historical sales data to learn demand patterns and predict future product quantities.

### Feature Engineering

Features may include:

- Date-based features
- Day of the week
- Month
- Year
- Weekend indicator
- Historical demand (Lag Features)
- Rolling average demand
- Store identification
- Product identification

### Models

Machine learning models considered for forecasting include:

- Random Forest Regressor
- Gradient Boosting Regressor
- HistGradientBoosting Regressor
- Historical Demand Baseline

Models are evaluated using a chronological train-test split to preserve the time-series nature of retail data.

### Evaluation Metrics

- **MAE** – Mean Absolute Error
- **RMSE** – Root Mean Squared Error
- **R² Score** – Coefficient of Determination

> Final model performance metrics will be reported based on actual model evaluation results.

## 📊 Interactive Dashboard

The Streamlit dashboard is designed to provide an interactive experience for exploring retail data and forecasting future demand.

### Dashboard Capabilities

- Upload retail CSV datasets
- Select stores and products
- Generate demand forecasts
- View key performance indicators
- Analyze demand trends
- Explore forecast charts
- View prediction tables
- Download forecast results

## 🗂️ Project Structure

```text
Retail-Demand-Forecasting/
│
├── data/
│   ├── raw/
│   │   └── sales.csv
│   └── processed/
│       └── cleaned_sales.csv
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   └── 02_exploratory_data_analysis.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   └── model_training.py
│
├── models/
│   └── trained_model.pkl
│
├── dashboard/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Data analysis and experimentation |
| Git & GitHub | Version control |

## 📁 Dataset

The dataset contains historical retail sales information.

| Column | Description |
|---|---|
| `date` | Date of the transaction |
| `item_id` | Product identifier |
| `quantity` | Quantity sold |
| `price_base` | Base price of the product |
| `sum_total` | Total sales value |
| `store_id` | Store identifier |

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Retail-Demand-Forecasting.git
```

### 2. Navigate to the Project Directory

```bash
cd Retail-Demand-Forecasting
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

## 📌 Expected Outcome

The project provides a machine learning-based demand forecasting system with an interactive dashboard that transforms historical retail sales data into actionable insights.

It demonstrates the complete Data Science workflow, from raw data processing and analysis to machine learning model development, evaluation, forecasting, and dashboard deployment.

## 🔮 Future Improvements

- Advanced time-series forecasting models
- Automated model retraining
- Real-time demand forecasting
- Inventory optimization
- Stockout risk analysis
- Reorder quantity recommendations
- Cloud deployment
- Integration with live retail systems

## 👨‍💻 Author

**Ayush Tiwari**

Data Science & Machine Learning Project

---

⭐ If you find this project interesting, feel free to explore the repository!
