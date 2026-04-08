# models/gold_predictor.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from typing import Tuple, Dict
from config.settings import Config
from models.feature_engineering import FeatureEngineer

class GoldPricePredictor:
    """Machine learning model for gold price prediction"""
    
    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=Config.RANDOM_FOREST_ESTIMATORS,
            random_state=Config.RANDOM_STATE,
            n_jobs=-1
        )
        self.feature_engineer = FeatureEngineer()
        self.feature_importance = None
        self.metrics = {}
        
    def train(self, df: pd.DataFrame) -> Tuple[float, float]:
        """Train the prediction model"""
        # Prepare features and target
        features = self.feature_engineer.prepare_features(df)
        features = self.feature_engineer.handle_missing_features(features)
        target = df['price'].shift(-1)  # Predict next day's price
        
        # Remove last row (no target)
        features = features[:-1]
        target = target[:-1]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, 
            test_size=Config.TEST_SIZE, 
            random_state=Config.RANDOM_STATE,
            shuffle=False  # Time series data
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Calculate feature importance
        self._calculate_feature_importance(features.columns)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Store metrics
        self.metrics = {
            'mae': mae,
            'r2': r2,
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
        }
        
        return mae, r2
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data"""
        features = self.feature_engineer.prepare_features(df)
        features = self.feature_engineer.handle_missing_features(features)
        predictions = self.model.predict(features)
        return predictions
    
    def predict_next_day(self, df: pd.DataFrame) -> float:
        """Predict next day's price"""
        features = self.feature_engineer.prepare_features(df.tail(1))
        features = self.feature_engineer.handle_missing_features(features)
        prediction = self.model.predict(features)[0]
        return prediction
    
    def _calculate_feature_importance(self, feature_names):
        """Calculate and store feature importance"""
        importance = self.model.feature_importances_
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def save_model(self, filepath: str):
        """Save trained model to disk"""
        joblib.dump(self.model, filepath)
        
    def load_model(self, filepath: str):
        """Load trained model from disk"""
        self.model = joblib.load(filepath)
    
    def get_model_info(self) -> Dict:
        """Get model performance information"""
        return {
            'model_type': 'Random Forest Regressor',
            'n_estimators': Config.RANDOM_FOREST_ESTIMATORS,
            'metrics': self.metrics,
            'top_features': self.feature_importance.head(5).to_dict() if self.feature_importance is not None else None
        }