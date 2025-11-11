# ==================== DEEPCSAT REAL-TIME DASHBOARD ====================
# File Name: deepcsat_dashboard.py
# Run Command: python deepcsat_dashboard.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Dashboard Libraries
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import random

# ML Libraries
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("✅ DeepCSAT Dashboard Libraries Imported Successfully!")

class DeepCSATDashboard:
    """
    Real-time Customer Satisfaction Monitoring Dashboard
    """
    
    def __init__(self):
        self.setup_page_config()
        self.load_css()
        self.initialize_data()
        
    def setup_page_config(self):
        """Setup Streamlit page configuration"""
        st.set_page_config(
            page_title="DeepCSAT - Real-time Customer Satisfaction",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
    def load_css(self):
        """Load custom CSS for styling"""
        st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 10px;
            border-left: 5px solid #1f77b4;
        }
        .alert-card {
            background-color: #ffcccc;
            padding: 1rem;
            border-radius: 10px;
            border-left: 5px solid #ff0000;
        }
        .positive-card {
            background-color: #ccffcc;
            padding: 1rem;
            border-radius: 10px;
            border-left: 5px solid #00cc00;
        }
        </style>
        """, unsafe_allow_html=True)
    
    def initialize_data(self):
        """Initialize sample data for dashboard"""
        # Generate sample customer data
        np.random.seed(42)
        self.n_customers = 1000
        
        self.customer_data = pd.DataFrame({
            'customer_id': range(1, self.n_customers + 1),
            'channel': np.random.choice(['Phone', 'Email', 'Chat', 'Social Media'], self.n_customers),
            'category': np.random.choice(['Returns', 'Product Query', 'Technical Support', 'Billing'], self.n_customers),
            'response_time': np.random.exponential(30, self.n_customers),
            'agent_tenure': np.random.choice(['0-30', '31-60', '61-90', '>90'], self.n_customers),
            'time_of_day': np.random.choice(['Morning', 'Afternoon', 'Evening', 'Night'], self.n_customers),
            'sentiment_score': np.random.uniform(-1, 1, self.n_customers),
            'actual_csat': np.random.randint(1, 6, self.n_customers)
        })
        
        # Generate predicted CSAT scores (slightly correlated with actual)
        self.customer_data['predicted_csat'] = np.clip(
            self.customer_data['actual_csat'] + np.random.normal(0, 0.5, self.n_customers), 1, 5
        ).round(1)
        
        # Create alerts for low CSAT predictions
        self.customer_data['alert'] = self.customer_data['predicted_csat'] < 3.0
        
    def create_header(self):
        """Create dashboard header"""
        st.markdown('<h1 class="main-header">📊 DeepCSAT - Real-time Customer Satisfaction Dashboard</h1>', 
                   unsafe_allow_html=True)
        
        # Current time and refresh button
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        with col2:
            if st.button('🔄 Refresh Data'):
                st.rerun()
        with col3:
            st.write("**Status:** 🟢 Live Monitoring Active")
    
    def display_key_metrics(self):
        """Display key performance metrics"""
        st.subheader("🎯 Key Performance Indicators")
        
        # Calculate metrics
        avg_csat = self.customer_data['predicted_csat'].mean()
        alert_count = self.customer_data['alert'].sum()
        satisfaction_rate = (self.customer_data['predicted_csat'] >= 4).mean() * 100
        avg_response_time = self.customer_data['response_time'].mean()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📈 Avg CSAT Score</h3>
                <h2>{avg_csat:.2f}/5.0</h2>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="alert-card">
                <h3>🚨 Active Alerts</h3>
                <h2>{alert_count}</h2>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class="positive-card">
                <h3>✅ Satisfaction Rate</h3>
                <h2>{satisfaction_rate:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>⏱️ Avg Response Time</h3>
                <h2>{avg_response_time:.1f}m</h2>
            </div>
            """, unsafe_allow_html=True)
    
    def display_alerts(self):
        """Display real-time alerts"""
        st.subheader("🚨 Real-time Alert System")
        
        alert_data = self.customer_data[self.customer_data['alert']].head(10)
        
        if not alert_data.empty:
            for _, alert in alert_data.iterrows():
                col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
                with col1:
                    st.error(f"**Customer {alert['customer_id']}** - {alert['channel']}")
                with col2:
                    st.write(f"Category: {alert['category']}")
                with col3:
                    st.write(f"Predicted CSAT: {alert['predicted_csat']}")
                with col4:
                    if st.button(f"Take Action", key=f"action_{alert['customer_id']}"):
                        st.success(f"Action taken for Customer {alert['customer_id']}")
        else:
            st.success("🎉 No active alerts! All customers are satisfied.")
    
    def display_channel_analysis(self):
        """Display multi-channel analysis"""
        st.subheader("📞 Multi-Channel Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Channel-wise CSAT distribution
            channel_csat = self.customer_data.groupby('channel')['predicted_csat'].mean().reset_index()
            fig = px.bar(channel_csat, x='channel', y='predicted_csat', 
                        title='Average CSAT by Channel',
                        color='predicted_csat',
                        color_continuous_scale='RdYlGn')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Channel distribution pie chart
            channel_dist = self.customer_data['channel'].value_counts()
            fig = px.pie(values=channel_dist.values, names=channel_dist.index,
                        title='Customer Interactions by Channel')
            st.plotly_chart(fig, use_container_width=True)
    
    def display_sentiment_analysis(self):
        """Display sentiment analysis"""
        st.subheader("😊 Customer Sentiment Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sentiment distribution
            fig = px.histogram(self.customer_data, x='sentiment_score', 
                             title='Customer Sentiment Distribution',
                             nbins=20, color_discrete_sequence=['#FF6B6B'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Sentiment vs CSAT correlation
            fig = px.scatter(self.customer_data, x='sentiment_score', y='predicted_csat',
                           title='Sentiment vs CSAT Correlation',
                           color='channel', trendline='lowess')
            st.plotly_chart(fig, use_container_width=True)
    
    def display_trend_analysis(self):
        """Display trend analysis"""
        st.subheader("📈 Performance Trends")
        
        # Simulate time series data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        trend_data = pd.DataFrame({
            'date': dates,
            'csat_score': 3.5 + np.random.normal(0, 0.3, 30).cumsum(),
            'alert_count': np.random.poisson(5, 30),
            'response_time': 25 + np.random.normal(0, 2, 30)
        })
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend_data['date'], y=trend_data['csat_score'],
                               mode='lines+markers', name='CSAT Score', line=dict(color='green')))
        fig.add_trace(go.Scatter(x=trend_data['date'], y=trend_data['alert_count'],
                               mode='lines+markers', name='Alert Count', line=dict(color='red')))
        fig.add_trace(go.Scatter(x=trend_data['date'], y=trend_data['response_time'],
                               mode='lines+markers', name='Response Time', line=dict(color='blue')))
        
        fig.update_layout(title='30-Day Performance Trends',
                         xaxis_title='Date',
                         yaxis_title='Metrics')
        
        st.plotly_chart(fig, use_container_width=True)
    
    def run_dashboard(self):
        """Run the complete dashboard"""
        self.create_header()
        self.display_key_metrics()
        
        # Create tabs for different sections
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🚨 Alerts", "📞 Channels", "😊 Sentiment"])
        
        with tab1:
            self.display_trend_analysis()
            
        with tab2:
            self.display_alerts()
            
        with tab3:
            self.display_channel_analysis()
            
        with tab4:
            self.display_sentiment_analysis()

# Run the dashboard
if __name__ == "__main__":
    dashboard = DeepCSATDashboard()
    dashboard.run_dashboard()