# requirements_installer.py
print("="*50)
print("📦 INSTALLING ALL REQUIRED LIBRARIES")
print("="*50)

required_libraries = [
    'pandas', 'numpy', 'matplotlib', 'seaborn', 'scikit-learn',
    'xgboost', 'lightgbm', 'plotly', 'streamlit', 'statsmodels',
    'nltk', 'textblob', 'shap', 'imbalanced-learn'
]

for lib in required_libraries:
    try:
        if lib == 'statsmodels':
            !pip install statsmodels
        elif lib == 'plotly':
            !pip install plotly==5.17.0
        elif lib == 'streamlit':
            !pip install streamlit
        else:
            __import__(lib)
        print(f"✅ {lib}: Already installed")
    except ImportError:
        print(f"📦 Installing {lib}...")
        !pip install {lib}
        print(f"✅ {lib}: Installed successfully")

print("\n🎯 ALL LIBRARIES INSTALLED SUCCESSFULLY!")