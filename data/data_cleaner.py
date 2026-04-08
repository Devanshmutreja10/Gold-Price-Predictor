# data/data_cleaner.py

import pandas as pd
import numpy as np
from typing import Optional, Tuple

class DataCleaner:
    """Handle data cleaning and preprocessing"""
    
    def __init__(self, outlier_threshold: float = 3):
        self.outlier_threshold = outlier_threshold
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main cleaning pipeline"""
        df_clean = df.copy()
        
        # Apply cleaning steps
        df_clean = self._remove_duplicates(df_clean)
        df_clean = self._handle_missing_values(df_clean)
        df_clean = self._remove_outliers(df_clean)
        df_clean = self._sort_by_date(df_clean)
        df_clean = self._validate_data(df_clean)
        
        return df_clean
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows based on date"""
        if 'date' in df.columns:
            return df.drop_duplicates(subset=['date'])
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values using forward fill then backward fill"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Updated: Use ffill() and bfill() instead of fillna(method=...)
        for col in numeric_cols:
            if col in df.columns:
                # Forward fill
                df[col] = df[col].ffill()
                # Backward fill for any remaining NaN at the start
                df[col] = df[col].bfill()
        
        # Handle any remaining NaN values (if all values were NaN)
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using Z-score method"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in df.columns and len(df[col]) > 0:
                # Calculate Z-scores
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val > 0:  # Avoid division by zero
                    z_scores = np.abs((df[col] - mean_val) / std_val)
                    df = df[z_scores < self.outlier_threshold]
        
        return df
    
    def _sort_by_date(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure data is sorted by date"""
        if 'date' in df.columns:
            return df.sort_values('date').reset_index(drop=True)
        return df
    
    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate data integrity"""
        # Check for negative prices
        if 'price' in df.columns:
            df = df[df['price'] > 0]
        
        # Check for reasonable price range
        if 'price' in df.columns and len(df) > 0:
            df = df[(df['price'] >= 1000) & (df['price'] <= 5000)]
        
        return df
    
    def get_cleaning_report(self, df_original: pd.DataFrame, df_cleaned: pd.DataFrame) -> dict:
        """Generate report on cleaning operations"""
        report = {
            'original_rows': len(df_original),
            'cleaned_rows': len(df_cleaned),
            'rows_removed': len(df_original) - len(df_cleaned),
            'removal_percentage': ((len(df_original) - len(df_cleaned)) / len(df_original)) * 100 if len(df_original) > 0 else 0
        }
        
        return report