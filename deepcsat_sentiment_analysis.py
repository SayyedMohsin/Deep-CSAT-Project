# ==================== DEEPCSAT SENTIMENT ANALYSIS ====================
# File Name: deepcsat_sentiment_analysis.py
# Run Command: python deepcsat_sentiment_analysis.py

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
except:
    nltk.download('vader_lexicon')

class DeepCSATSentimentAnalysis:
    """
    Advanced Sentiment Analysis for Customer Feedback
    """
    
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.initialize_sample_data()
        
    def initialize_sample_data(self):
        """Initialize sample customer feedback data"""
        self.feedback_data = pd.DataFrame({
            'feedback_id': range(1, 101),
            'customer_id': np.random.randint(1000, 2000, 100),
            'channel': np.random.choice(['Phone', 'Email', 'Chat', 'Social Media'], 100),
            'feedback_text': self.generate_sample_feedback(),
            'rating': np.random.randint(1, 6, 100),
            'timestamp': pd.date_range('2024-01-01', periods=100, freq='H')
        })
    
    def generate_sample_feedback(self):
        """Generate sample customer feedback texts"""
        positive_feedback = [
            "Great service! The agent was very helpful and resolved my issue quickly.",
            "Excellent support team. Very professional and knowledgeable.",
            "Outstanding customer service. Will definitely recommend to others.",
            "Quick response and effective solution. Very satisfied!",
            "The support agent went above and beyond to help me. Amazing experience!"
        ]
        
        negative_feedback = [
            "Very poor service. The agent was rude and unhelpful.",
            "Terrible experience. Issue not resolved after multiple calls.",
            "Worst customer service ever. Will not use this service again.",
            "Extremely disappointed with the support provided.",
            "The agent had no knowledge about the product. Waste of time."
        ]
        
        neutral_feedback = [
            "Service was okay. Nothing special but got the job done.",
            "Average experience. The agent was polite but took time to resolve.",
            "Standard service. Met basic expectations.",
            "The issue was resolved but took longer than expected.",
            "Moderate experience. Could be better but not terrible."
        ]
        
        all_feedback = positive_feedback + negative_feedback + neutral_feedback
        return np.random.choice(all_feedback, 100)
    
    def analyze_sentiment_textblob(self, text):
        """Analyze sentiment using TextBlob"""
        analysis = TextBlob(text)
        return analysis.sentiment.polarity
    
    def analyze_sentiment_vader(self, text):
        """Analyze sentiment using VADER"""
        scores = self.sia.polarity_scores(text)
        return scores['compound']
    
    def categorize_sentiment(self, score):
        """Categorize sentiment score"""
        if score >= 0.05:
            return 'Positive'
        elif score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'
    
    def perform_sentiment_analysis(self):
        """Perform comprehensive sentiment analysis"""
        print("🔄 Performing Sentiment Analysis...")
        
        # Analyze sentiment using both methods
        self.feedback_data['sentiment_textblob'] = self.feedback_data['feedback_text'].apply(
            self.analyze_sentiment_textblob
        )
        self.feedback_data['sentiment_vader'] = self.feedback_data['feedback_text'].apply(
            self.analyze_sentiment_vader
        )
        
        # Categorize sentiments
        self.feedback_data['sentiment_category'] = self.feedback_data['sentiment_vader'].apply(
            self.categorize_sentiment
        )
        
        # Calculate average sentiment by channel
        channel_sentiment = self.feedback_data.groupby('channel')['sentiment_vader'].mean()
        
        print("✅ Sentiment Analysis Completed!")
        return channel_sentiment
    
    def create_sentiment_report(self):
        """Create comprehensive sentiment analysis report"""
        # Perform analysis
        channel_sentiment = self.perform_sentiment_analysis()
        
        print("\n" + "="*60)
        print("📊 DEEPCSAT SENTIMENT ANALYSIS REPORT")
        print("="*60)
        
        # Overall statistics
        print(f"\n📈 Overall Sentiment Statistics:")
        print(f"   Total Feedback: {len(self.feedback_data)}")
        print(f"   Average Sentiment: {self.feedback_data['sentiment_vader'].mean():.3f}")
        print(f"   Positive Feedback: {(self.feedback_data['sentiment_category'] == 'Positive').sum()}")
        print(f"   Negative Feedback: {(self.feedback_data['sentiment_category'] == 'Negative').sum()}")
        print(f"   Neutral Feedback: {(self.feedback_data['sentiment_category'] == 'Neutral').sum()}")
        
        # Channel-wise analysis
        print(f"\n📞 Channel-wise Sentiment Analysis:")
        for channel, sentiment in channel_sentiment.items():
            sentiment_emoji = "😊" if sentiment > 0.1 else "😐" if sentiment > -0.1 else "😞"
            print(f"   {channel}: {sentiment:.3f} {sentiment_emoji}")
        
        # Sample feedback analysis
        print(f"\n🔍 Sample Feedback Analysis:")
        sample_feedback = self.feedback_data.sample(5)
        for _, feedback in sample_feedback.iterrows():
            sentiment_emoji = "😊" if feedback['sentiment_category'] == 'Positive' else "😐" if feedback['sentiment_category'] == 'Neutral' else "😞"
            print(f"   {sentiment_emoji} [{feedback['channel']}] {feedback['feedback_text'][:50]}...")
    
    def visualize_sentiment_analysis(self):
        """Create visualizations for sentiment analysis"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Sentiment Distribution
        sentiment_counts = self.feedback_data['sentiment_category'].value_counts()
        ax1.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
               colors=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax1.set_title('Sentiment Distribution')
        
        # 2. Channel-wise Sentiment
        channel_sentiment = self.feedback_data.groupby('channel')['sentiment_vader'].mean()
        ax2.bar(channel_sentiment.index, channel_sentiment.values, color=['#FFA726', '#AB47BC', '#26A69A', '#EC407A'])
        ax2.set_title('Average Sentiment by Channel')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Sentiment vs Rating
        sentiment_rating = self.feedback_data.groupby('rating')['sentiment_vader'].mean()
        ax3.plot(sentiment_rating.index, sentiment_rating.values, marker='o', color='#5C6BC0')
        ax3.set_title('Sentiment vs Customer Rating')
        ax3.set_xlabel('Rating')
        ax3.set_ylabel('Sentiment Score')
        
        # 4. Sentiment Over Time
        self.feedback_data['hour'] = self.feedback_data['timestamp'].dt.hour
        hourly_sentiment = self.feedback_data.groupby('hour')['sentiment_vader'].mean()
        ax4.plot(hourly_sentiment.index, hourly_sentiment.values, marker='s', color='#26C6DA')
        ax4.set_title('Sentiment Trend by Hour')
        ax4.set_xlabel('Hour of Day')
        ax4.set_ylabel('Average Sentiment')
        
        plt.tight_layout()
        plt.show()

# Run sentiment analysis
if __name__ == "__main__":
    sentiment_analyzer = DeepCSATSentimentAnalysis()
    sentiment_analyzer.create_sentiment_report()
    sentiment_analyzer.visualize_sentiment_analysis()