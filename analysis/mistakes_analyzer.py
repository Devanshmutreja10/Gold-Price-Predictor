# analysis/mistakes_analyzer.py

import pandas as pd
import numpy as np

class MistakesAnalyzer:
    """Analyze common gold buying mistakes with data insights"""
    
    def __init__(self):
        self.mistakes = self._initialize_mistakes()
    
    def _initialize_mistakes(self):
        """Initialize common mistakes database"""
        return {
            "Buying at Peak Prices": {
                "description": "Purchasing gold when prices are at historical highs due to FOMO",
                "impact": "Significant paper losses when prices correct",
                "avoidance": "Use dollar-cost averaging instead of lump sum purchases",
                "data_insight": "Historical data shows prices correct 15-20% after peaks",
                "quantified_impact": 0.15  # 15% average loss
            },
            "Ignoring Making Charges": {
                "description": "Overlooking high making charges on jewelry purchases",
                "impact": "Paying 10-25% above gold value, losing immediately",
                "avoidance": "Buy gold ETFs or coins with minimal premiums",
                "data_insight": "Making charges reduce effective returns by 2-3% annually",
                "quantified_impact": 0.20  # 20% premium loss
            },
            "No Exit Strategy": {
                "description": "Holding gold indefinitely without profit-taking targets",
                "impact": "Missing opportunities to book profits during rallies",
                "avoidance": "Set price targets and trailing stop-losses",
                "data_insight": "Gold sees 8-10% corrections every 18 months on average",
                "quantified_impact": 0.10  # 10% opportunity loss
            },
            "Ignoring Correlations": {
                "description": "Not considering inverse relationship with dollar and interest rates",
                "impact": "Buying when conditions favor gold price decline",
                "avoidance": "Monitor USD index and Fed policy before purchases",
                "data_insight": "Gold has -0.7 correlation with USD index",
                "quantified_impact": 0.12  # 12% loss from poor timing
            },
            "Physical Storage Issues": {
                "description": "Underestimating storage costs and security risks",
                "impact": "Annual costs of 0.5-1% of gold value",
                "avoidance": "Use digital gold or allocated storage",
                "data_insight": "Storage costs reduce net returns by 15% over 20 years",
                "quantified_impact": 0.0075  # 0.75% annual cost
            }
        }
    
    def analyze_mistake_impact(self, df: pd.DataFrame, mistake_name: str) -> dict:
        """Quantify the impact of a specific mistake on returns"""
        if mistake_name not in self.mistakes:
            return {"error": "Mistake not found"}
        
        mistake = self.mistakes[mistake_name]
        
        # Calculate impact based on historical data
        if mistake_name == "Buying at Peak Prices":
            impact = self._calculate_peak_impact(df)
        elif mistake_name == "Ignoring Correlations":
            impact = self._calculate_correlation_impact(df)
        else:
            impact = mistake['quantified_impact']
        
        return {
            "mistake": mistake_name,
            "description": mistake['description'],
            "quantified_impact": impact,
            "financial_loss_per_1000": impact * 1000,
            "avoidance_strategy": mistake['avoidance']
        }
    
    def _calculate_peak_impact(self, df: pd.DataFrame) -> float:
        """Calculate average loss from buying at peaks"""
        prices = df['price'].values
        peaks = []
        
        # Find local peaks
        for i in range(1, len(prices) - 1):
            if prices[i] > prices[i-1] and prices[i] > prices[i+1]:
                peaks.append(prices[i])
        
        if not peaks:
            return 0.15
        
        # Calculate average drop after peaks
        avg_drop = 0
        for peak in peaks:
            future_prices = prices[prices > peak]
            if len(future_prices) > 0:
                drop = (peak - future_prices[0]) / peak
                avg_drop += drop
        
        return avg_drop / len(peaks) if peaks else 0.15
    
    def _calculate_correlation_impact(self, df: pd.DataFrame) -> float:
        """Calculate impact of ignoring correlations"""
        correlation = df['price'].corr(df['usd_index'])
        # Higher negative correlation means more impact
        impact = abs(correlation) * 0.15
        return min(impact, 0.25)  # Cap at 25%
    
    def get_all_mistakes_with_impact(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get all mistakes with their quantified impacts"""
        results = []
        for mistake_name in self.mistakes.keys():
            analysis = self.analyze_mistake_impact(df, mistake_name)
            results.append(analysis)
        
        return pd.DataFrame(results)
    
    def generate_advice(self, df: pd.DataFrame, investment_amount: float) -> str:
        """Generate personalized investment advice"""
        current_price = df['price'].iloc[-1]
        avg_price = df['price'].mean()
        current_rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50
        
        advice_pieces = []
        
        # Price position advice
        if current_price > avg_price * 1.1:
            advice_pieces.append("⚠️ Price is 10% above average - consider waiting for dip")
        elif current_price < avg_price * 0.9:
            advice_pieces.append("✅ Price is below average - good buying opportunity")
        
        # RSI advice
        if current_rsi > 70:
            advice_pieces.append("⚠️ Market is overbought - avoid buying at peak")
        elif current_rsi < 30:
            advice_pieces.append("✅ Market is oversold - good entry point")
        
        # Strategy recommendation
        if len(advice_pieces) == 0:
            advice_pieces.append("📊 Market is neutral - use dollar-cost averaging")
        
        # Add specific recommendations
        advice_pieces.append(f"💰 For ${investment_amount:,}, consider splitting into 3-4 monthly purchases")
        advice_pieces.append("📈 Set target prices for profit booking (e.g., +15% from entry)")
        
        return "\n".join(advice_pieces)