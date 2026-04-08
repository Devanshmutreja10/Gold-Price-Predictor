# models/feature_engineering.py

import pandas as pd
import numpy as np
from config.settings import Config

class FeatureEngineer:
    """Prepare and engineer features for the prediction model"""
    
    def __init__(self):
        self.feature_columns = Config.FEATURE_COLUMNS
        self.lag_days = Config.LAG_DAYS
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all features for modeling"""
        features = self._extract_base_features(df)
        features = self._add_lag_features(features, df)
        features = self._add_rolling_statistics(features, df)
        features = self._add_interaction_features(features, df)
        
        return features
    
    def _extract_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract base feature columns"""
        available_cols = [col for col in self.feature_columns if col in df.columns]
        return df[available_cols].copy()
    
    def _add_lag_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add lagged price features"""
        for lag in self.lag_days:
            features[f'price_lag_{lag}'] = df['price'].shift(lag)
        return features
    
    def _add_rolling_statistics(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling window statistics"""
        features['price_ma_7'] = df['price'].rolling(7).mean()
        features['price_std_7'] = df['price'].rolling(7).std()
        
        if 'volume' in df.columns:
            features['volume_ma_5'] = df['volume'].rolling(5).mean()
        
        if 'volatility' in df.columns:
            features['volatility_ma_5'] = df['volatility'].rolling(5).mean()
        
        return features
    
    def _add_interaction_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features between variables"""
        if 'price' in df.columns and 'usd_index' in df.columns:
            features['gold_usd_interaction'] = df['price'] * df['usd_index']
        
        if 'price' in df.columns and 'oil_price' in df.columns:
            features['gold_oil_ratio'] = df['price'] / (df['oil_price'] + 1)
        
        if 'inflation_rate' in df.columns and 'interest_rate' in df.columns:
            features['inflation_interest_spread'] = df['inflation_rate'] - df['interest_rate']
        
        return features
    
    def handle_missing_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in engineered features"""
        # Use ffill() and bfill() instead of fillna(method=...)
        features = features.ffill().bfill()
        # Fill any remaining NaN with 0
        features = features.fillna(0)
        return features