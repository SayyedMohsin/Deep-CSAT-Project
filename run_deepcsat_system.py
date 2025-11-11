# ==================== COMPLETE DEEPCSAT SYSTEM RUNNER ====================
# File Name: run_deepcsat_system.py
# Run Command: python run_deepcsat_system.py

import os
import sys
import subprocess
import time
from datetime import datetime

class DeepCSATSystemRunner:
    """
    Complete DeepCSAT System Runner - Manages all components
    """
    
    def __init__(self):
        self.components = {
            'dashboard': 'deepcsat_dashboard.py',
            'alerts': 'deepcsat_alert_system.py', 
            'sentiment': 'deepcsat_sentiment_analysis.py'
        }
        
    def check_dependencies(self):
        """Check and install required dependencies"""
        print("🔧 Checking Dependencies...")
        
        required_packages = [
            'streamlit', 'plotly', 'pandas', 'numpy', 'scikit-learn',
            'xgboost', 'lightgbm', 'textblob', 'nltk', 'seaborn'
        ]
        
        for package in required_packages:
            try:
                __import__(package)
                print(f"   ✅ {package}")
            except ImportError:
                print(f"   📦 Installing {package}...")
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
        
        print("✅ All Dependencies Ready!")
    
    def run_component(self, component_name):
        """Run a specific component"""
        if component_name in self.components:
            file_path = self.components[component_name]
            print(f"🚀 Starting {component_name}...")
            
            try:
                if component_name == 'dashboard':
                    # Run Streamlit dashboard
                    subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', file_path])
                else:
                    # Run other components directly
                    subprocess.Popen([sys.executable, file_path])
                    
                print(f"✅ {component_name} started successfully!")
                return True
                
            except Exception as e:
                print(f"❌ Failed to start {component_name}: {e}")
                return False
        else:
            print(f"❌ Unknown component: {component_name}")
            return False
    
    def run_all_components(self):
        """Run all DeepCSAT components"""
        print("\n" + "="*60)
        print("🚀 STARTING COMPLETE DEEPCSAT SYSTEM")
        print("="*60)
        
        # Check dependencies first
        self.check_dependencies()
        
        print(f"\n🕒 System Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Start all components
        for component in self.components.keys():
            self.run_component(component)
            time.sleep(2)  # Brief pause between components
        
        print("\n🎉 ALL COMPONENTS STARTED SUCCESSFULLY!")
        print("\n📋 ACCESS INSTRUCTIONS:")
        print("   1. 📊 Dashboard: http://localhost:8501")
        print("   2. 🚨 Alerts: Check console for real-time alerts") 
        print("   3. 😊 Sentiment: Check console for analysis report")
        print("\n⏹️  Press Ctrl+C to stop all components")
        
        # Keep the runner alive
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Shutting down DeepCSAT System...")
    
    def show_system_status(self):
        """Show current system status"""
        print("\n" + "="*60)
        print("📊 DEEPCSAT SYSTEM STATUS")
        print("="*60)
        
        for component, file in self.components.items():
            if os.path.exists(file):
                status = "✅ Ready"
            else:
                status = "❌ Missing"
            print(f"   {component.capitalize()}: {status}")

# Main execution
if __name__ == "__main__":
    runner = DeepCSATSystemRunner()
    
    print("🌐 DEEPCSAT - Customer Satisfaction Prediction System")
    print("Choose an option:")
    print("1. 🚀 Run Complete System")
    print("2. 📊 Run Dashboard Only") 
    print("3. 🚨 Run Alert System Only")
    print("4. 😊 Run Sentiment Analysis Only")
    print("5. 📋 Check System Status")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == '1':
        runner.run_all_components()
    elif choice == '2':
        runner.run_component('dashboard')
    elif choice == '3':
        runner.run_component('alerts')
    elif choice == '4':
        runner.run_component('sentiment')
    elif choice == '5':
        runner.show_system_status()
    else:
        print("❌ Invalid choice!")