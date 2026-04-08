# utils/visualization.py

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from config.settings import Config

class Visualizer:
    """Create interactive visualizations for gold price analysis"""
    
    @staticmethod
    def plot_price_with_ma(df: pd.DataFrame, title: str = "Gold Price Trend"):
        """Plot gold price with moving averages"""
        fig = go.Figure()
        
        # Add price line
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=df['price'],
            mode='lines',
            name='Gold Price',
            line=dict(color=Config.GOLD_COLOR, width=2)
        ))
        
        # Add moving averages
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=df['ma_7'],
            mode='lines',
            name='7-day MA',
            line=dict(color=Config.RED_COLOR, width=1, dash='dash')
        ))
        
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=df['ma_30'],
            mode='lines',
            name='30-day MA',
            line=dict(color=Config.BLUE_COLOR, width=1, dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Price (USD/oz)',
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def plot_predictions(df: pd.DataFrame, predictions: np.ndarray, title: str = "Actual vs Predicted Prices"):
        """Plot actual vs predicted prices"""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=df['price'],
            mode='lines',
            name='Actual Price',
            line=dict(color=Config.GOLD_COLOR, width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=predictions,
            mode='lines',
            name='Predicted Price',
            line=dict(color=Config.RED_COLOR, width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Price (USD/oz)',
            height=500,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def plot_feature_importance(feature_importance_df: pd.DataFrame, top_n: int = 10):
        """Plot feature importance bar chart"""
        top_features = feature_importance_df.head(top_n)
        
        fig = px.bar(
            top_features,
            x='importance',
            y='feature',
            orientation='h',
            title=f'Top {top_n} Features Impacting Gold Prices',
            color='importance',
            color_continuous_scale='Viridis'
        )
        
        fig.update_layout(height=500, template='plotly_white')
        return fig
    
    @staticmethod
    def plot_correlation_matrix(df: pd.DataFrame, columns: list):
        """Plot correlation matrix heatmap"""
        corr_matrix = df[columns].corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Market Correlations",
            color_continuous_scale='RdBu',
            zmin=-1, zmax=1
        )
        
        fig.update_layout(height=500, template='plotly_white')
        return fig
    
    @staticmethod
    def plot_seasonal_patterns(df: pd.DataFrame):
        """Plot monthly return patterns"""
        df['month'] = df['date'].dt.month
        monthly_returns = df.groupby('month')['returns'].mean()
        
        fig = px.bar(
            x=monthly_returns.index,
            y=monthly_returns.values,
            title="Average Monthly Returns",
            labels={'x': 'Month', 'y': 'Average Return (%)'},
            color=monthly_returns.values,
            color_continuous_scale='RdYlGn'
        )
        
        fig.update_layout(height=400, template='plotly_white')
        return fig
    
    @staticmethod
    def plot_risk_metrics(df: pd.DataFrame):
        """Create risk metrics dashboard"""
        returns = df['returns'].dropna()
        
        fig = go.Figure()
        
        # Add return distribution
        fig.add_trace(go.Histogram(
            x=returns,
            nbinsx=50,
            name='Returns Distribution',
            marker_color=Config.BLUE_COLOR,
            opacity=0.7
        ))
        
        # Add normal distribution for comparison
        x_norm = np.linspace(returns.min(), returns.max(), 100)
        y_norm = len(returns) * np.exp(-0.5 * ((x_norm - returns.mean()) / returns.std()) ** 2) / (returns.std() * np.sqrt(2 * np.pi))
        
        fig.add_trace(go.Scatter(
            x=x_norm,
            y=y_norm,
            mode='lines',
            name='Normal Distribution',
            line=dict(color=Config.RED_COLOR, width=2, dash='dash')
        ))
        
        fig.update_layout(
            title='Daily Returns Distribution',
            xaxis_title='Daily Return (%)',
            yaxis_title='Frequency',
            height=400,
            template='plotly_white'
        )
        
        return fig