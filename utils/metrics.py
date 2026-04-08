# utils/metrics.py

import pandas as pd
import numpy as np

class MetricsCalculator:
    """Calculate various financial metrics for gold investment"""
    
    @staticmethod
    def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02):
        """Calculate Sharpe ratio"""
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.sqrt(252) * excess_returns.mean() / returns.std()
    
    @staticmethod
    def calculate_max_drawdown(prices: pd.Series):
        """Calculate maximum drawdown"""
        rolling_max = prices.expanding().max()
        drawdowns = (prices - rolling_max) / rolling_max
        return drawdowns.min()
    
    @staticmethod
    def calculate_var(returns: pd.Series, confidence_level: float = 0.95):
        """Calculate Value at Risk"""
        return np.percentile(returns, (1 - confidence_level) * 100)
    
    @staticmethod
    def calculate_cvar(returns: pd.Series, confidence_level: float = 0.95):
        """Calculate Conditional Value at Risk (Expected Shortfall)"""
        var = MetricsCalculator.calculate_var(returns, confidence_level)
        return returns[returns <= var].mean()
    
    @staticmethod
    def calculate_calmar_ratio(returns: pd.Series, prices: pd.Series):
        """Calculate Calmar ratio (return / max drawdown)"""
        annual_return = (1 + returns.mean()) ** 252 - 1
        max_dd = abs(MetricsCalculator.calculate_max_drawdown(prices))
        return annual_return / max_dd if max_dd != 0 else 0
    
    @staticmethod
    def get_complete_risk_profile(df: pd.DataFrame) -> dict:
        """Generate complete risk profile"""
        returns = df['returns'].dropna()
        prices = df['price']
        
        return {
            'sharpe_ratio': MetricsCalculator.calculate_sharpe_ratio(returns),
            'max_drawdown': MetricsCalculator.calculate_max_drawdown(prices),
            'var_95': MetricsCalculator.calculate_var(returns, 0.95),
            'cvar_95': MetricsCalculator.calculate_cvar(returns, 0.95),
            'calmar_ratio': MetricsCalculator.calculate_calmar_ratio(returns, prices),
            'volatility': returns.std() * np.sqrt(252),
            'positive_days_pct': (returns > 0).sum() / len(returns) * 100,
            'avg_return': returns.mean() * 252 * 100  # Annualized percentage
        }