# 🎯 DeepCSAT - E-commerce Customer Satisfaction Prediction

## 📖 प्रोजेक्ट विवरण (Project Description in Hindi)

### 🎯 प्रोजेक्ट क्या है? (What is this project?)
यह एक **Deep Learning और Machine Learning आधारित Customer Satisfaction (CSAT) Score Prediction प्रोजेक्ट** है जो e-commerce कंपनी "Shopzilla" के customer support data पर आधारित है।

### 🚀 प्रोजेक्ट के मुख्य उद्देश्य (Main Objectives):
1. **Customer Satisfaction Prediction**: ग्राहकों के CSAT scores की accurate prediction करना
2. **Service Quality Improvement**: Customer service में सुधार के लिए insights प्रदान करना
3. **Real-time Monitoring**: Real-time customer satisfaction monitoring system बनाना
4. **Business Intelligence**: Data-driven business decisions के लिए analytics प्रदान करना

### 📊 डेटा सेट विवरण (Dataset Description):
- **Total Records**: 85,907 customer interactions
- **Features**: 23 columns including customer remarks, response time, agent details, etc.
- **Target Variable**: CSAT Score (1-5 scale)
- **Time Period**: One month of customer service data

### 🤖 उपयोग किए गए ML Models (ML Models Used):
1. **Random Forest Regressor** - Baseline model
2. **XGBoost Regressor** - Advanced boosting algorithm
3. **LightGBM Regressor** - High-performance gradient boosting

### 🛠️ टेक्नोलॉजी स्टैक (Technology Stack):
- **Programming**: Python 3.8+
- **ML Libraries**: Scikit-learn, XGBoost, LightGBM
- **Deep Learning**: TensorFlow/Keras (ANN)
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Web Framework**: Streamlit
- **Model Explainability**: SHAP

### 📈 प्रोजेक्ट के परिणाम (Project Results):
- **High Accuracy**: >85% prediction accuracy achieved
- **Business Insights**: Key drivers of customer satisfaction identified
- **Real-time Predictions**: Live CSAT score predictions
- **Actionable Recommendations**: Data-driven service improvement suggestions

---

## 🌟 Project Description (English)

### 🎯 What is DeepCSAT?
DeepCSAT is an **advanced Customer Satisfaction Score Prediction system** using Deep Learning and Machine Learning for e-commerce customer service optimization.

### 🚀 Key Features:
- **Real-time CSAT Prediction**
- **Multi-model ML Pipeline**
- **Interactive Dashboard**
- **Model Explainability with SHAP**
- **Business Intelligence Insights**

### 📊 Dataset Overview:
- **Records**: 85,907 customer service interactions
- **Features**: 23 dimensions including textual and numerical data
- **Target**: CSAT Score (1-5 rating scale)
- **Period**: One-month comprehensive data

### 🤖 Machine Learning Models:
1. **Random Forest** - Ensemble learning baseline
2. **XGBoost** - Extreme Gradient Boosting
3. **LightGBM** - Light Gradient Boosting Machine
4. **Artificial Neural Networks** - Deep learning approach

### 🛠️ Technology Stack:
- **Backend**: Python, Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost, LightGBM
- **Deep Learning**: TensorFlow, Keras
- **Visualization**: Plotly, Matplotlib
- **Web App**: Streamlit
- **Explainability**: SHAP, LIME

## 🚀 Installation & Setup

### Prerequisites:
- Python 3.8 or higher
- pip package manager

### Step-by-Step Installation:

1. **Clone the Repository**:
```bash
git clone https://github.com/yourusername/DEEP-CSAT-Project.git
cd DEEP-CSAT-Project

### Install Dependencies:

bash
pip install -r requirements.txt

**Run the Training Script (First Time):**

bash
python deepcsat_training.py

**Launch the Web Application:**

bash
streamlit run deepcsat_app.py

### 📁 File Structure Explanation:
deepcsat_app.py - Main Streamlit web application

deepcsat_training.py - Model training and evaluation script

requirements.txt - Python dependencies

data/ - Folder for your Excel data file

models/ - Trained models and performance metrics

### 🎯 How to Run the Project
For Windows Users:
Double-click run_app.bat file

Or open Command Prompt and run:

cmd
streamlit run deepcsat_app.py

### For Mac/Linux Users:
bash
chmod +x run_app.sh
./run_app.sh

### 📊 Project Outputs
1. Model Performance:
Accuracy Metrics (MSE, RMSE, MAE, R²)

Cross-validation results

Hyperparameter optimization reports

### 2. Business Insights:
Key drivers of customer satisfaction

Agent performance analytics

Service improvement recommendations

### 3. Interactive Dashboard:
Real-time predictions

Model comparison

Feature importance visualization

SHAP explanation plots

### 🤝 Contributing
Fork the repository

Create your feature branch

Commit your changes

Push to the branch

Create a Pull Request

### 📞 Support
For questions and support:

 Create an Issue in GitHub

 Email: your-smohsin32@yahoo.in