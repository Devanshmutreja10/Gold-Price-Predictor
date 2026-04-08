# data/data_generator.py

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from config.settings import Config

class GoldDataGenerator:
    """Generate synthetic gold price data with realistic patterns"""
    
    def __init__(self, seed=None):
        self.seed = seed or Config.DATA_SEED
        np.random.seed(self.seed)
        
    def generate_data(self, days=None):
        """Generate complete synthetic gold price dataset"""
        days = days or Config.DEFAULT_DAYS
        
        # Generate dates
        dates = self._generate_dates(days)
        
        # Generate price components
        base_price = Config.BASE_GOLD_PRICE
        trend = self._generate_trend(days)
        seasonal = self._generate_seasonality(days)
        weekly = self._generate_weekly_pattern(days)
        economic = self._generate_economic_factor(days)
        inflation = self._generate_inflation_effect(days)
        geopolitical = self._generate_geopolitical_events(days)
        noise = self._generate_noise(days)
        
        # Combine all factors
        prices = base_price + trend + seasonal + weekly + economic + inflation + geopolitical + noise
        prices = np.maximum(prices, 1000)  # Ensure positive prices
        
        # Create complete dataset
        data = self._create_full_dataset(dates, prices)
        
        return data
    
    def _generate_dates(self, days):
        """Generate date range"""
        dates = [datetime.now() - timedelta(days=x) for x in range(days)]
        dates.reverse()
        return dates
    
    def _generate_trend(self, days):
        """Generate long-term trend"""
        return np.linspace(0, 200, days)
    
    def _generate_seasonality(self, days):
        """Generate seasonal patterns (annual cycles)"""
        return 50 * np.sin(np.linspace(0, 4 * np.pi, days))
    
    def _generate_weekly_pattern(self, days):
        """Generate weekly trading patterns"""
        return 10 * np.sin(np.linspace(0, 20 * np.pi, days))
    
    def _generate_economic_factor(self, days):
        """Generate economic indicator effects"""
        economic = np.random.randn(days) * 15
        return pd.Series(economic).rolling(30).mean().fillna(0).values
    
    def _generate_inflation_effect(self, days):
        """Generate inflation impact"""
        return np.cumsum(np.random.randn(days) * 0.5)
    
    def _generate_geopolitical_events(self, days):
        """Generate random geopolitical events"""
        geopolitical = np.zeros(days)
        event_days = np.random.choice(days, size=15, replace=False)
        
        for day in event_days:
            impact = np.random.uniform(20, 50)
            duration = np.random.randint(5, 15)
            geopolitical[day:min(day + duration, days)] += impact
            
        return geopolitical
    
    def _generate_noise(self, days):
        """Generate random market noise"""
        return np.random.randn(days) * 8
    
    def _create_full_dataset(self, dates, prices):
        """Create complete dataset with all features"""
        days = len(dates)
        
        data = pd.DataFrame({
            'date': dates,
            'price': prices,
            'volume': np.random.randint(1000, 10000, days),
            'inflation_rate': 2 + np.cumsum(np.random.randn(days) * 0.1),
            'interest_rate': 3 + np.sin(np.linspace(0, 4 * np.pi, days)) + np.random.randn(days) * 0.5,
            'usd_index': 90 + np.cumsum(np.random.randn(days) * 0.2),
            'stock_market': 3000 + np.cumsum(np.random.randn(days) * 10),
            'oil_price': 70 + 10 * np.sin(np.linspace(0, 6 * np.pi, days)) + np.random.randn(days) * 3
        })
        
        # Calculate derived metrics
        data['returns'] = data['price'].pct_change() * 100
        data['volatility'] = data['returns'].rolling(20).std()
        data['sentiment'] = np.random.choice(['Bullish', 'Bearish', 'Neutral'], days, p=[0.4, 0.3, 0.3])
        
        # Technical indicators
        data['ma_7'] = data['price'].rolling(Config.MA_SHORT).mean()
        data['ma_30'] = data['price'].rolling(Config.MA_LONG).mean()
        data['rsi'] = self._calculate_rsi(data['price'])
        
        return data
    
    def _calculate_rsi(self, prices):
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=Config.RSI_PERIOD).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=Config.RSI_PERIOD).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi