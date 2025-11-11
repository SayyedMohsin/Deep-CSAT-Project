# ==================== DEEPCSAT ALERT SYSTEM ====================
# File Name: deepcsat_alert_system.py
# Run Command: python deepcsat_alert_system.py

import pandas as pd
import numpy as np
import smtplib
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart
import time
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DeepCSATAlertSystem:
    """
    Real-time Alert System for Low CSAT Predictions
    """
    
    def __init__(self):
        self.initialize_alert_rules()
        self.setup_email_config()
        
    def initialize_alert_rules(self):
        """Initialize alert rules and thresholds"""
        self.alert_rules = {
            'low_csat_threshold': 3.0,
            'high_priority_threshold': 2.0,
            'response_time_threshold': 45,  # minutes
            'batch_size': 10,
            'check_interval': 60  # seconds
        }
        
    def setup_email_config(self):
        """Setup email configuration for alerts"""
        self.email_config = {
            'smtp_server': 'smtp.gmail.com',
            'smtp_port': 587,
            'sender_email': 'alerts@deepcsat.com',
            'sender_password': 'your_password_here',
            'recipients': ['manager@company.com', 'team@company.com']
        }
    
    def generate_sample_alerts(self, n_alerts=5):
        """Generate sample alert data"""
        alerts = []
        for i in range(n_alerts):
            alert = {
                'alert_id': f"ALT_{datetime.now().strftime('%Y%m%d')}_{i}",
                'customer_id': np.random.randint(1000, 9999),
                'customer_name': f"Customer_{np.random.randint(100, 999)}",
                'channel': np.random.choice(['Phone', 'Email', 'Chat']),
                'predicted_csat': round(np.random.uniform(1.5, 3.0), 1),
                'issue_category': np.random.choice(['Returns', 'Technical', 'Billing', 'Product']),
                'response_time': np.random.randint(30, 120),
                'timestamp': datetime.now(),
                'priority': 'HIGH' if np.random.random() > 0.7 else 'MEDIUM'
            }
            alerts.append(alert)
        return alerts
    
    def send_email_alert(self, alert_data):
        """Send email alert for critical issues"""
        try:
            # Create message
            message = MimeMultipart()
            message['From'] = self.email_config['sender_email']
            message['To'] = ', '.join(self.email_config['recipients'])
            message['Subject'] = f"🚨 DeepCSAT Alert: {alert_data['customer_name']}"
            
            # Create email body
            body = f"""
            ⚠️ CUSTOMER SATISFACTION ALERT ⚠️
            
            Customer: {alert_data['customer_name']}
            Customer ID: {alert_data['customer_id']}
            Channel: {alert_data['channel']}
            Predicted CSAT: {alert_data['predicted_csat']}/5.0
            Issue Category: {alert_data['issue_category']}
            Response Time: {alert_data['response_time']} minutes
            Priority: {alert_data['priority']}
            Time: {alert_data['timestamp']}
            
            Recommended Actions:
            1. Immediate follow-up required
            2. Escalate to senior agent
            3. Offer compensation if applicable
            4. Document interaction details
            
            Best regards,
            DeepCSAT Alert System
            """
            
            message.attach(MimeText(body, 'plain'))
            
            # Send email (commented out for safety)
            # server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            # server.starttls()
            # server.login(self.email_config['sender_email'], self.email_config['sender_password'])
            # server.send_message(message)
            # server.quit()
            
            print(f"📧 Email alert prepared for {alert_data['customer_name']}")
            return True
            
        except Exception as e:
            print(f"❌ Email sending failed: {e}")
            return False
    
    def send_sms_alert(self, alert_data):
        """Send SMS alert (simulated)"""
        print(f"📱 SMS Alert: Low CSAT ({alert_data['predicted_csat']}) for {alert_data['customer_name']}")
        return True
    
    def create_alert_dashboard(self):
        """Create console-based alert dashboard"""
        print("\n" + "="*60)
        print("🚨 DEEPCSAT REAL-TIME ALERT DASHBOARD")
        print("="*60)
        
        while True:
            # Generate new alerts
            alerts = self.generate_sample_alerts(3)
            
            print(f"\n🕒 Last Check: {datetime.now().strftime('%H:%M:%S')}")
            print(f"📊 Active Alerts: {len(alerts)}")
            
            for i, alert in enumerate(alerts, 1):
                print(f"\n🔴 ALERT #{i}")
                print(f"   Customer: {alert['customer_name']} (ID: {alert['customer_id']})")
                print(f"   Channel: {alert['channel']}")
                print(f"   Predicted CSAT: {alert['predicted_csat']}/5.0")
                print(f"   Category: {alert['issue_category']}")
                print(f"   Priority: {alert['priority']}")
                
                # Send alerts based on priority
                if alert['priority'] == 'HIGH':
                    self.send_email_alert(alert)
                    self.send_sms_alert(alert)
                    print("   ✅ High-priority alerts sent!")
                else:
                    print("   ℹ️ Medium priority - monitoring")
            
            print(f"\n⏰ Next check in {self.alert_rules['check_interval']} seconds...")
            time.sleep(self.alert_rules['check_interval'])

# Run the alert system
if __name__ == "__main__":
    alert_system = DeepCSATAlertSystem()
    alert_system.create_alert_dashboard()