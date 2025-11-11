# model_training.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class DeepCSATModel:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def load_data(self, file_path):
        """Load and preprocess data"""
        print("📂 Loading data...")
        self.df = pd.read_excel(file_path)
        
        # Basic preprocessing
        self.df['CSAT Score'] = pd.to_numeric(self.df['CSAT Score'], errors='coerce')
        
        # Select numeric features
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if 'CSAT Score' in numeric_cols:
            self.X = self.df[numeric_cols].drop('CSAT Score', axis=1)
            self.y = self.df['CSAT Score']
            
            # Handle missing values
            self.X = self.X.fillna(self.X.median())
            self.y = self.y.fillna(self.y.median())
            
            self.feature_names = self.X.columns.tolist()
            print(f"✅ Data loaded: {self.X.shape}")
        else:
            # Create synthetic data for demo
            np.random.seed(42)
            self.X = pd.DataFrame(np.random.randn(1000, 5), 
                                columns=[f'feature_{i}' for i in range(5)])
            self.y = pd.Series(np.random.randint(1, 6, 1000))
            self.feature_names = self.X.columns.tolist()
            print("✅ Synthetic data created for demo")
    
    def preprocess_data(self):
        """Preprocess the data"""
        print("🔄 Preprocessing data...")
        
        # Scale features
        self.X_scaled = self.scaler.fit_transform(self.X)
        self.X_scaled = pd.DataFrame(self.X_scaled, columns=self.feature_names)
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.2, random_state=42
        )
        
        print(f"✅ Data preprocessed: Train {self.X_train.shape}, Test {self.X_test.shape}")
    
    def train_models(self):
        """Train all three models"""
        print("🤖 Training models...")
        
        # 1. Random Forest
        print("🌲 Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf_model
        
        # 2. XGBoost
        print("🚀 Training XGBoost...")
        xgb_model = XGBRegressor(n_estimators=100, random_state=42)
        xgb_model.fit(self.X_train, self.y_train)
        self.models['XGBoost'] = xgb_model
        
        # 3. LightGBM
        print("💡 Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
        lgb_model.fit(self.X_train, self.y_train)
        self.models['LightGBM'] = lgb_model
        
        print("✅ All models trained successfully!")
    
    def evaluate_models(self):
        """Evaluate all models"""
        print("📊 Evaluating models...")
        
        results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(self.X_test)
            
            results[name] = {
                'MSE': mean_squared_error(self.y_test, y_pred),
                'RMSE': np.sqrt(mean_squared_error(self.y_test, y_pred)),
                'MAE': mean_absolute_error(self.y_test, y_pred),
                'R2': r2_score(self.y_test, y_pred)
            }
            
            print(f"   {name}: R² = {results[name]['R2']:.4f}")
        
        return results
    
    def get_feature_importance(self, model_name):
        """Get feature importance for a model"""
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_imp = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return feature_imp
        return None
    
    def predict_csat(self, input_features):
        """Predict CSAT score for new data"""
        # Scale input features
        input_scaled = self.scaler.transform([input_features])
        
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(input_scaled)[0]
        
        return predictions
    
    def save_models(self):
        """Save trained models"""
        print("💾 Saving models...")
        
        for name, model in self.models.items():
            joblib.dump(model, f'models/{name.lower().replace(" ", "_")}_model.pkl')
        
        joblib.dump(self.scaler, 'models/scaler.pkl')
        print("✅ Models saved successfully!")

# Main execution
if __name__ == "__main__":
    # Create model instance
    csat_model = DeepCSATModel()
    
    # Load data (replace with your actual file path)
    csat_model.load_data('data/deep_Customer_support_data.xlsx')
    
    # Preprocess data
    csat_model.preprocess_data()
    
    # Train models
    csat_model.train_models()
    
    # Evaluate models
    results = csat_model.evaluate_models()
    
    # Save models
    csat_model.save_models()
    
    print("\n🎯 Model Training Completed!")
    print("📊 Final Results:")
    for model, metrics in results.items():
        print(f"   {model}: R² = {metrics['R2']:.4f}, RMSE = {metrics['RMSE']:.4f}")