import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------------------------------------------------
# 1. STREAMLIT APP CONFIGURATION & STYLE
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Philippine Rice Price Forecasting Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom plot styling to match notebook specs
plt.rcParams['figure.figsize'] = (14, 5)
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# -----------------------------------------------------------------------------
# 2. DATA LOADING & CACHING PIPELINE (CRISP-DM: Data Understanding & Prep)
# -----------------------------------------------------------------------------
@st.cache_data
def load_and_preprocess_data(file_path):
    # Load the raw dataset
    df_raw = pd.read_csv(file_path, low_memory=False)
    
    # Isolate Retail Regular Milled Rice observations as stated in notebook scope
    df_rice = df_raw[
        (df_raw['commodity'] == 'Rice (regular, milled)') & 
        (df_raw['pricetype'] == 'Retail')
    ].copy()
    
    # Convert date strings intodatetime objects
    df_rice['date'] = pd.to_datetime(df_rice['date'])
    
    # Form a uniform monthly time-series by calculating national monthly average prices
    df_monthly = df_rice.groupby('date')['price'].mean().reset_index()
    df_monthly = df_monthly.sort_values('date').reset_index(drop=True)
    
    # -------------------------------------------------------------------------
    # FEATURE ENGINEERING ENGINE
    # -------------------------------------------------------------------------
    df_features = df_monthly.copy()
    
    # Temporal Calendar Extraction
    df_features['year'] = df_features['date'].dt.year
    df_features['month'] = df_features['date'].dt.month
    df_features['quarter'] = df_features['date'].dt.quarter
    
    # Lag-Based Predictors (1-month, 2-month, 3-month windows)
    df_features['price_lag_1'] = df_features['price'].shift(1)
    df_features['price_lag_2'] = df_features['price'].shift(2)
    df_features['price_lag_3'] = df_features['price'].shift(3)
    
    # Volatility Transformations (Rolling statistical derivatives)
    df_features['price_diff_1'] = df_features['price_lag_1'].diff(1)
    df_features['rolling_mean_3'] = df_features['price_lag_1'].rolling(window=3).mean()
    df_features['rolling_std_3'] = df_features['price_lag_1'].rolling(window=3).std()
    
    # Drop rows containing NaNs introduced by lag creation
    df_features = df_features.dropna().reset_index(drop=True)
    
    return df_raw, df_rice, df_features

# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION & FILE INTAKE
# -----------------------------------------------------------------------------
st.sidebar.title("🌾 Rice Price Forecasting")
st.sidebar.markdown("**Author:** Mary Josan S. Gallardo  \n**Course:** BSCS-DS 2C")

uploaded_file = st.sidebar.file_uploader(
    "Upload 'wfp_food_prices_phl.csv' file", 
    type=["csv"]
)

# Sidebar Navigation Control Room
page = st.sidebar.radio(
    "Navigate CRISP-DM Stages:",
    [
        "1. Project Charter & Overview",
        "2. Data Exploration (EDA)",
        "3. Feature Engineering Matrix",
        "4. Model Arena & Evaluation",
        "5. Operational Forecasting Desk"
    ]
)

# Early breakout condition if dataset hasn't been mounted yet
if uploaded_file is None:
    st.info("💡 Please upload the WFP Philippines Food Prices CSV dataset via the sidebar panel to begin.")
    
    # Showcase Project Meta-information even without explicit data source
    st.title("Philippine Food Price Forecasting Application")
    st.markdown("""
    ### Project Mandate & Operational Framework
    This intelligence platform maps an end-to-end **CRISP-DM (Cross-Industry Standard Process for Data Mining)** pipeline 
    to mitigate **reactive market positioning** workflows. Anticipating national rice retail adjustments 30–90 days ahead 
    enables regulatory bodies (such as the **NFA** and **DA**) to deploy tactical buffers proactively before pricing shocks cascade to consumers.
    """)
    st.stop()

# Load datasets into application state
df_raw, df_rice, df_features = load_and_preprocess_data(uploaded_file)

# -----------------------------------------------------------------------------
# PAGE 1: BUSINESS UNDERSTANDING & OVERVIEW
# -----------------------------------------------------------------------------
if page == "1. Project Charter & Overview":
    st.title("📋 Project Charter & Business Framework")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Raw Observations Compiled", f"{df_raw.shape[0]:,}")
    col2.metric("Rice Records Filtered", f"{df_rice.shape[0]:,}")
    col3.metric("Forecasting Horizon Active", "Next 3 Months")

    st.markdown("""
    ### 1.1 Organizational Statement & Core Mandate
    The **National Food Authority (NFA)** and the **Department of Agriculture (DA)** stand as primary regulatory safe-guards 
    defending Philippine household stability against inflationary commodity spikes. Managing staple grain supplies effectively 
    demands transitioning from a historically **reactive posture** to a highly **proactive early warning** capability.
    
    ### 1.2 The Core Problem
    Lagging diagnostic monitoring causes regulatory intervention gaps during severe climate events (e.g., El Niño, typhoons) or 
    supply chain disruptions. This application optimizes supply positioning strategies using historic time-series data to predict price surges.
    
    ### 1.3 Target KPIs & Mission Success Parameters
    - **Primary Vector:** Average National Monthly Retail Price of Rice (Regular Milled)
    - **Systemic Goal:** Deliver accurate forecasts **3 months in advance**
    - **Acceptance Threshold:** Model must sustain a **Mean Absolute Error (MAE) < ₱3.00/kg** on out-of-sample data points.
    """)
    
    with st.expander("🔎 Preview Raw Data Ingestion Stream"):
        st.dataframe(df_raw.head(20), use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 2: EXPLORATORY DATA ANALYSIS (EDA)
# -----------------------------------------------------------------------------
elif page == "2. Data Exploration (EDA)":
    st.title("📊 Exploratory Data Analysis & Historical Diagnostics")
    
    st.subheader("Historical Timeline: National Rice Price Index (2000 - 2026)")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df_features['date'], df_features['price'], color='#1f77b4', linewidth=2.5, label='National Average')
    ax.set_ylabel("Retail Price (PHP / KG)")
    ax.set_xlabel("Operational Timeline")
    st.pyplot(fig)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Seasonal Baseline Distribution Analysis")
        fig2, ax2 = plt.subplots()
        sns.boxplot(data=df_features, x='month', y='price', ax=ax2, palette="Blues")
        ax2.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax2.set_ylabel("Price (PHP/KG)")
        st.pyplot(fig2)
        st.caption("Inspect patterns reflecting annual harvest cyclical drawdowns and seasonal weather pressures.")
        
    with col2:
        st.subheader("Statistical Price Trajectory Spread")
        fig3, ax3 = plt.subplots()
        sns.histplot(df_features['price'], kde=True, color='green', ax=ax3)
        ax3.set_xlabel("Price points (PHP/KG)")
        st.pyplot(fig3)

# -----------------------------------------------------------------------------
# PAGE 3: FEATURE ENGINEERING MATRIX
# -----------------------------------------------------------------------------
elif page == "3. Feature Engineering Matrix":
    st.title("⚙️ Feature Engineering & Matrix Transformation")
    st.markdown("""
    To map complex time dependencies into structures standard machine learning algorithms can interpret, the data is 
    transformed using calendar variables, lagged targets, and rolling window standard deviation metrics.
    """)
    
    st.subheader("Processed Engine Input Feature Space (Sample Tail View)")
    st.dataframe(df_features.tail(15), use_container_width=True)
    
    st.subheader("Feature Interaction Correlation Heatmap Matrix")
    fig, ax = plt.subplots(figsize=(10, 6))
    corr_cols = ['price', 'year', 'month', 'price_lag_1', 'price_lag_2', 'price_lag_3', 'price_diff_1', 'rolling_mean_3', 'rolling_std_3']
    sns.heatmap(df_features[corr_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

# -----------------------------------------------------------------------------
# PAGE 4: MODEL ARENA & EVALUATION
# -----------------------------------------------------------------------------
elif page == "4. Model Arena & Evaluation":
    st.title("🤖 Supervised Machine Learning Model Arena")
    
    # Execution split setup matching notebook logic: Temporal Train/Test validation
    # Split chronologically to simulate actual out-of-sample deployment conditions
    split_idx = int(len(df_features) * 0.8)
    train_set = df_features.iloc[:split_idx]
    test_set = df_features.iloc[split_idx:]
    
    feature_predictors = [
        'year', 'month', 'quarter', 'price_lag_1', 'price_lag_2', 
        'price_lag_3', 'price_diff_1', 'rolling_mean_3', 'rolling_std_3'
    ]
    target_vector = 'price'
    
    X_train, y_train = train_set[feature_predictors], train_set[target_vector]
    X_test, y_test = test_set[feature_predictors], test_set[target_vector]
    
    # Scale feature dimensions
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Instantiate Estimators
    lr_model = LinearRegression()
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
    
    # Fit Candidate Architectures
    lr_model.fit(X_train_scaled, y_train)
    rf_model.fit(X_train, y_train)
    xgb_model.fit(X_train, y_train)
    
    # Generate Predictions
    preds_lr = lr_model.predict(X_test_scaled)
    preds_rf = rf_model.predict(X_test)
    preds_xgb = xgb_model.predict(X_test)
    
    # Metric Compiler Engine
    def compile_metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        return mae, mse, rmse, r2

    m_lr = compile_metrics(y_test, preds_lr)
    m_rf = compile_metrics(y_test, preds_rf)
    m_xgb = compile_metrics(y_test, preds_xgb)
    
    summary_df = pd.DataFrame({
        "Algorithm Performance": ["Linear Regression", "Random Forest Regressor", "XGBoost Regressor"],
        "MAE (₱/kg)": [m_lr[0], m_rf[0], m_xgb[0]],
        "MSE Metric": [m_lr[1], m_rf[1], m_xgb[1]],
        "RMSE (₱/kg)": [m_lr[2], m_rf[2], m_xgb[2]],
        "R² Score": [m_lr[3], m_rf[3], m_xgb[3]]
    })
    
    st.subheader("Out-of-Sample Performance Scorecard")
    st.dataframe(summary_df.style.highlight_min(subset=["MAE (₱/kg)", "RMSE (₱/kg)"], color="lightgreen"), use_container_width=True)
    
    # Check if any model meets the operation requirement of MAE < PHP 3.00
    st.markdown("### Operational Validation Status")
    best_mae = summary_df["MAE (₱/kg)"].min()
    if best_mae <= 3.00:
        st.success(f"🎯 Threshold Cleared: The top performing architecture registers an MAE of **₱{best_mae:.2f}/kg**, beating the maximum ₱3.00/kg allowance.")
    else:
        st.warning(f"⚠️ Notice: Best model MAE of **₱{best_mae:.2f}/kg** exceeds the target operational precision threshold of ₱3.00/kg. Consider expanding feature engineering inputs or trying alternate architectures.")

    # Visual Forecast Comparison
    st.subheader("Validation Set Model Comparison Trajectories")
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(test_set['date'].values, y_test.values, label="Actual Ground Truth", color="black", linewidth=2)
    ax.plot(test_set['date'].values, preds_lr, label="Linear Regression Forecast", linestyle="--", alpha=0.7)
    ax.plot(test_set['date'].values, preds_rf, label="Random Forest Forecast", linestyle="--", alpha=0.7)
    ax.plot(test_set['date'].values, preds_xgb, label="XGBoost Regressor Forecast", color="red", linewidth=2)
    ax.set_ylabel("Price (PHP/KG)")
    ax.legend(loc="upper left")
    st.pyplot(fig)

# -----------------------------------------------------------------------------
# PAGE 5: OPERATIONAL FORECASTING DESK
# -----------------------------------------------------------------------------
else:
    st.title("🔮 Operational Forecasting Desk & Early Warning Panel")
    st.markdown("""
    Use this interactive console to run multi-month forward predictions. The engine uses your historical model pipeline 
    to dynamically evaluate forward-looking price shifts based on user-defined inputs.
    """)
    
    # Retrieve latest structural anchoring context from data history
    latest_record = df_features.iloc[-1]
    last_known_price = latest_record['price']
    last_known_date = latest_record['date']
    
    st.info(f"📅 **Context Anchor:** Last available actual price record points to **₱{last_known_price:.2f}/kg** on **{last_known_date.strftime('%B %Y')}**")
    
    st.subheader("Scenario Control Console")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        sim_shift_1 = st.slider("Projected month-1 variation (PHP)", -5.0, 5.0, 0.0, step=0.1)
    with col2:
        sim_shift_2 = st.slider("Projected month-2 variation (PHP)", -5.0, 5.0, 0.0, step=0.1)
    with col3:
        sim_shift_3 = st.slider("Projected month-3 variation (PHP)", -5.0, 5.0, 0.0, step=0.1)
        
    # Fit practical XGBoost configuration using full historical records for production use
    feature_predictors = [
        'year', 'month', 'quarter', 'price_lag_1', 'price_lag_2', 
        'price_lag_3', 'price_diff_1', 'rolling_mean_3', 'rolling_std_3'
    ]
    
    prod_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
    prod_model.fit(df_features[feature_predictors], df_features['price'])
    
    # Recursive Multi-Step Auto-Forecaster Engine
    forecast_records = []
    current_history = df_features.copy()
    shifts = [sim_shift_1, sim_shift_2, sim_shift_3]
    
    for idx, delta in enumerate(shifts):
        # Calculate upcoming timestamp coordinate
        next_date = last_known_date + pd.DateOffset(months=idx+1)
        
        # Build required structural predictors
        lag1 = current_history.iloc[-1]['price']
        lag2 = current_history.iloc[-2]['price']
        lag3 = current_history.iloc[-3]['price']
        diff1 = lag1 - lag2
        
        recent_window = [lag1, lag2, lag3]
        r_mean = np.mean(recent_window)
        r_std = np.std(recent_window)
        
        input_payload = pd.DataFrame([{
            'year': next_date.year,
            'month': next_date.month,
            'quarter': (next_date.month - 1) // 3 + 1,
            'price_lag_1': lag1,
            'price_lag_2': lag2,
            'price_lag_3': lag3,
            'price_diff_1': diff1,
            'rolling_mean_3': r_mean,
            'rolling_std_3': r_std
        }])
        
        # Run prediction step
        raw_pred = float(prod_model.predict(input_payload)[0])
        final_adjusted_forecast = raw_pred + delta
        
        # Append generated record back into tracking environment
        new_row_dict = input_payload.iloc[0].to_dict()
        new_row_dict['date'] = next_date
        new_row_dict['price'] = final_adjusted_forecast
        
        current_history = pd.concat([current_history, pd.DataFrame([new_row_dict])], ignore_index=True)
        
        forecast_records.append({
            "Target Month": next_date.strftime('%Y-%m'),
            "Model Raw Estimate": f"₱{raw_pred:.2f}/kg",
            "Simulated Offset Adjust": f"₱{delta:+.2f}/kg",
            "Final Actionable Prediction": f"₱{final_adjusted_forecast:.2f}/kg"
        })
        
    st.subheader("Proactive Early Advisory Target Matrices")
    st.table(pd.DataFrame(forecast_records))
    
    # Plot forecast trend
    st.subheader("Forward-Looking Production Projection Extension")
    fig4, ax4 = plt.subplots(figsize=(14, 5))
    # Plot final two years of data for clear scale perspective
    historical_slice = df_features.tail(24)
    ax4.plot(historical_slice['date'], historical_slice['price'], label="Observed Prices", color="black", marker='o')
    
    forecast_slice = current_history.tail(3)
    ax4.plot(forecast_slice['date'], forecast_slice['price'], label="Projected Actionable Forecast Window", color="red", linestyle="--", marker='X', markersize=10)
    ax4.set_ylabel("Price Points (PHP/KG)")
    ax4.legend(loc="upper left")
    st.pyplot(fig4)
