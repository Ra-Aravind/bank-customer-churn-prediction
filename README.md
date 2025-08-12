# 📊 Customer Churn Prediction Dashboard

> An interactive Streamlit dashboard for predicting customer churn using a Random Forest Classifier. Supports single and batch predictions, feature importance analysis, and interactive visualizations. Includes data preprocessing, model training, and is ready for deployment on Streamlit Cloud.

---

## 🚀 Features
- **Customer Churn Prediction**: Predict if a customer will churn based on given details.
- **Batch Prediction**: Upload CSV files for bulk predictions.
- **Interactive Visualizations**: Feature importance, pivot tables, and charts.
- **Data Preprocessing**: Cleans and transforms raw data.
- **Model Training**: Trains a Random Forest Classifier.
- **Deployable on Streamlit Cloud**.

---

## 📂 Project Structure

├── app.py # Streamlit dashboard
├── model.py # Model training script
├── processed.py # Data preprocessing script
├── data/
│ ├── raw/ # Raw dataset
│ ├── processed/ # Processed dataset
├── model/
│ ├── churn_model.pkl # Trained model
│ ├── feature_names.pkl # Features list
│ ├── model_accuracy.pkl # Accuracy score
│ ├── feature_importances.pkl # Feature importance
├── requirements.txt # Dependencies
└── README.md # Documentation


---

## ⚙️ Installation
1. **Clone the repository**
```bash
git clone https://github.com/your-username/customer-churn-dashboard.git
cd customer-churn-dashboard


HOW TO RUN:

Prepare and preprocess data

Place Bank_Churn_Data.csv in data/raw/

python processed.py
python model.py
streamlit run app.py


📜 License
Licensed under the MIT License.

yaml
Copy code

---

Do you want me to also make you a **GitHub repository banner image** so your repo lo