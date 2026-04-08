# config/settings.py

class Config:
    """Configuration settings for the gold price predictor"""
    
    # Data generation parameters
    BASE_GOLD_PRICE = 1800
    DATA_SEED = 42
    DEFAULT_DAYS = 1000
    
    # Model parameters
    RANDOM_FOREST_ESTIMATORS = 100
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Feature columns
    FEATURE_COLUMNS = [
        'volume', 'inflation_rate', 'interest_rate', 
        'usd_index', 'stock_market', 'oil_price', 
        'volatility', 'rsi'
    ]
    
    # Lag features
    LAG_DAYS = [1, 3, 5]
    
    # Technical indicators
    MA_SHORT = 7
    MA_LONG = 30
    RSI_PERIOD = 14
    
    # Visualization colors
    GOLD_COLOR = '#FFD700'
    RED_COLOR = '#FF4444'
    GREEN_COLOR = '#00C853'
    BLUE_COLOR = '#2196F3'
    
    # Investment strategies
    STRATEGIES = ['Lump Sum', 'Dollar Cost Average (Monthly)', 'Buy on Dips']

class Paths:
    """File paths for the project"""
    
    DATA_DIR = 'data/raw/'
    PROCESSED_DIR = 'data/processed/'
    MODELS_DIR = 'models/saved/'
    LOGS_DIR = 'logs/'
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        import os
        for dir_path in [cls.DATA_DIR, cls.PROCESSED_DIR, cls.MODELS_DIR, cls.LOGS_DIR]:
            os.makedirs(dir_path, exist_ok=True)