import sys
import subprocess

def check_and_install_packages():
    """Check and install missing packages"""
    required_packages = {
        'sklearn': 'scikit-learn',
        'streamlit': 'streamlit',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'plotly': 'plotly'
    }
    
    missing_packages = []
    for module, package in required_packages.items():
        try:
            __import__(module)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing packages: {missing_packages}")
        print("Installing missing packages...")
        for package in missing_packages:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print("✅ All packages installed! Please restart the app.")
        sys.exit(0)

# Run the check
check_and_install_packages()

# Now continue with normal imports
import streamlit as st
import pandas as pd

import streamlit as st
import pandas as pd
from datetime import datetime
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_generator import GoldDataGenerator
from data.data_cleaner import DataCleaner
from models.gold_predictor import GoldPricePredictor
from analysis.mistakes_analyzer import MistakesAnalyzer
from utils.visualization import Visualizer
from utils.metrics import MetricsCalculator
from config.settings import Config, Paths

# Page configuration
st.set_page_config(
    page_title="Gold Price Predictor",
    page_icon="🥇",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FFD700;
        text-align: center;
        margin-bottom: 1rem;
    }
    .warning-box {
        background-color: #ffeb3b;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'data_generated' not in st.session_state:
        st.session_state.data_generated = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None

def generate_and_clean_data(days):
    """Generate and clean gold price data"""
    with st.spinner("Generating synthetic gold price data..."):
        generator = GoldDataGenerator()
        df_raw = generator.generate_data(days)
    
    with st.spinner("Cleaning and preprocessing data..."):
        cleaner = DataCleaner()
        df_clean = cleaner.clean_data(df_raw)
        cleaning_report = cleaner.get_cleaning_report(df_raw, df_clean)
    
    return df_clean, cleaning_report

def train_prediction_model(df):
    """Train the prediction model"""
    with st.spinner("Training machine learning model..."):
        predictor = GoldPricePredictor()
        mae, r2 = predictor.train(df)
    
    return predictor, mae, r2

def main():
    st.markdown("<h1 class='main-header'>🥇 Gold Price Predictor & Investment Guide</h1>", 
                unsafe_allow_html=True)
    
    # Initialize
    initialize_session_state()
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    days = st.sidebar.slider("Select data period (days)", 365, 2000, 1000)
    
    if st.sidebar.button("🔄 Generate New Data", type="primary"):
        st.session_state.df, cleaning_report = generate_and_clean_data(days)
        st.session_state.predictor, mae, r2 = train_prediction_model(st.session_state.df)
        st.session_state.data_generated = True
        st.session_state.model_trained = True
        st.session_state.metrics = {
            'mae': mae,
            'r2': r2,
            'cleaning_report': cleaning_report
        }
        st.sidebar.success(f"✅ Data generated! R² Score: {r2:.3f}")
    
    # Main content tabs
    if st.session_state.data_generated:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Price Analysis",
            "🔮 Price Predictions",
            "💰 Investment Simulator",
            "⚠️ Common Mistakes",
            "📊 Risk & Insights"
        ])
        
        df = st.session_state.df
        predictor = st.session_state.predictor
        
        with tab1:
            st.header("Gold Price Historical Analysis")
            
            # Price chart
            fig = Visualizer.plot_price_with_ma(df, "Gold Price Trend with Moving Averages")
            st.plotly_chart(fig, use_container_width=True)
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            current_price = df['price'].iloc[-1]
            price_change = df['price'].pct_change().iloc[-1] * 100
            volatility = df['volatility'].iloc[-1]
            rsi = df['rsi'].iloc[-1]
            
            with col1:
                st.metric("Current Price", f"${current_price:.2f}")
            with col2:
                st.metric("Daily Change", f"{price_change:.2f}%", 
                         delta=f"{price_change:.2f}%" if price_change != 0 else None)
            with col3:
                st.metric("30-day Volatility", f"{volatility:.2f}%")
            with col4:
                st.metric("Current RSI", f"{rsi:.1f}")
        
        with tab2:
            st.header("Price Predictions")
            
            # Generate predictions
            predictions = predictor.predict(df)
            next_day_pred = predictor.predict_next_day(df)
            
            # Prediction chart
            fig = Visualizer.plot_predictions(df.tail(100), predictions[-100:])
            st.plotly_chart(fig, use_container_width=True)
            
            # Model performance
            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"📈 **Model Performance**\n\n- MAE: ${st.session_state.metrics['mae']:.2f}\n- R² Score: {st.session_state.metrics['r2']:.3f}")
            with col2:
                st.success(f"🔮 **Next Day Prediction**\n\nPredicted Price: ${next_day_pred:.2f}\nConfidence: {st.session_state.metrics['r2']*100:.1f}%")
            with col3:
                potential_return = ((next_day_pred - current_price) / current_price) * 100
                st.metric("Potential Return", f"{potential_return:.2f}%", 
                         delta=f"{potential_return:.2f}%" if potential_return != 0 else None)
            
            # Feature importance
            st.subheader("Feature Importance Analysis")
            fig = Visualizer.plot_feature_importance(predictor.feature_importance)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.header("Investment Strategy Simulator")
            
            col1, col2 = st.columns(2)
            with col1:
                investment_amount = st.number_input("Investment Amount ($)", 1000, 100000, 10000, step=1000)
                strategy = st.selectbox("Investment Strategy", Config.STRATEGIES)
            
            with col2:
                holding_period = st.slider("Holding Period (months)", 1, 60, 12)
                risk_tolerance = st.select_slider("Risk Tolerance", ["Low", "Medium", "High"])
            
            if st.button("📊 Simulate Returns", type="primary"):
                # Calculate returns based on strategy
                historical_prices = df['price'].tail(holding_period).values
                current_price = df['price'].iloc[-1]
                
                if strategy == "Lump Sum":
                    gold_units = investment_amount / current_price
                    final_value = gold_units * historical_prices[-1]
                    
                elif strategy == "Dollar Cost Average (Monthly)":
                    monthly_investment = investment_amount / holding_period
                    gold_units = 0
                    for i in range(min(holding_period, len(historical_prices))):
                        gold_units += monthly_investment / historical_prices[i]
                    final_value = gold_units * historical_prices[-1]
                    
                else:  # Buy on dips
                    avg_price = historical_prices.mean()
                    dip_threshold = avg_price * 0.95
                    dip_prices = historical_prices[historical_prices <= dip_threshold]
                    if len(dip_prices) > 0:
                        gold_units = investment_amount / dip_prices.mean()
                        final_value = gold_units * historical_prices[-1]
                    else:
                        final_value = investment_amount * 1.05  # 5% return if no dips
                
                return_pct = ((final_value - investment_amount) / investment_amount) * 100
                
                st.markdown(f"""
                <div class='success-box'>
                    <h3>📊 Simulation Results</h3>
                    <p><strong>Initial Investment:</strong> ${investment_amount:,.2f}</p>
                    <p><strong>Final Value:</strong> ${final_value:,.2f}</p>
                    <p><strong>Total Return:</strong> <span style='color: {"green" if return_pct > 0 else "red"}; font-size: 1.2rem;'>{return_pct:.2f}%</span></p>
                    <p><strong>Annualized Return:</strong> {((1 + return_pct/100) ** (12/holding_period) - 1) * 100:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)
        
        with tab4:
            st.header("Common Mistakes Gold Buyers Make")
            
            analyzer = MistakesAnalyzer()
            
            # Show mistakes
            mistakes_df = analyzer.get_all_mistakes_with_impact(df)
            
            for _, mistake in mistakes_df.iterrows():
                with st.expander(f"🚨 {mistake['mistake']}"):
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.markdown(f"**Description:** {mistake['description']}")
                        st.markdown(f"**Impact:** {mistake['financial_loss_per_1000']:.2f} loss per $1000 invested")
                        st.markdown(f"**How to Avoid:** {mistake['avoidance_strategy']}")
                    with col2:
                        st.metric("Quantified Impact", f"{mistake['quantified_impact']*100:.1f}% loss")
            
            # Personalized advice
            st.subheader("🎯 Personalized Investment Advice")
            advice = analyzer.generate_advice(df, investment_amount if 'investment_amount' in locals() else 10000)
            st.markdown(f"""
            <div class='info-box'>
                {advice}
            </div>
            """, unsafe_allow_html=True)
        
        with tab5:
            st.header("Risk Metrics & Market Insights")
            
            # Risk profile
            risk_profile = MetricsCalculator.get_complete_risk_profile(df)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Sharpe Ratio", f"{risk_profile['sharpe_ratio']:.2f}")
                st.metric("Max Drawdown", f"{risk_profile['max_drawdown']*100:.1f}%")
            with col2:
                st.metric("VaR (95%)", f"{risk_profile['var_95']:.2f}%")
                st.metric("CVaR (95%)", f"{risk_profile['cvar_95']:.2f}%")
            with col3:
                st.metric("Annual Volatility", f"{risk_profile['volatility']:.1f}%")
                st.metric("Positive Days", f"{risk_profile['positive_days_pct']:.1f}%")
            
            # Correlation matrix
            st.subheader("Market Correlations")
            correlation_cols = ['price', 'inflation_rate', 'interest_rate', 'usd_index', 'oil_price']
            fig = Visualizer.plot_correlation_matrix(df, correlation_cols)
            st.plotly_chart(fig, use_container_width=True)
            
            # Seasonal patterns
            st.subheader("Seasonal Patterns")
            fig = Visualizer.plot_seasonal_patterns(df)
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk visualization
            st.subheader("Return Distribution Analysis")
            fig = Visualizer.plot_risk_metrics(df)
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        # Welcome screen
        st.info("👈 Click 'Generate New Data' in the sidebar to start the analysis!")
        
        st.markdown("""
        ### 🎯 What this tool does:
        
        1. **Generates realistic synthetic gold price data** with multiple market factors
        2. **Cleans and preprocesses** the data for accurate analysis
        3. **Trains a machine learning model** to predict future prices
        4. **Identifies common investment mistakes** and quantifies their impact
        5. **Provides interactive simulations** for different investment strategies
        
        ### 📊 Key Features:
        - Real-time price predictions
        - Risk metrics calculation
        - Strategy simulation
        - Educational insights about gold investing
        """)

if __name__ == "__main__":
    main()