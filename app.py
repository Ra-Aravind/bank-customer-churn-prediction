# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from streamlit_lottie import st_lottie
import requests
import plotly.express as px

st.set_page_config(page_title="📊 Customer Churn Dashboard", layout="wide")

# Load model & metadata
model = joblib.load('model/churn_model.pkl')
feature_names = joblib.load('model/feature_names.pkl')
accuracy = joblib.load('model/model_accuracy.pkl')
importances = joblib.load('model/feature_importances.pkl')

# Load Lottie animation
def load_lottie_url(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

churn_lottie = load_lottie_url("https://lottie.host/3a6539fa-bc1b-4d27-8ff3-b3a7c0a8e2d4/Oy1P84UyMz.json")

# Title
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown(f"**✅ Model accuracy:** `{accuracy:.2%}`")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔮 Predict", 
    "📊 Charts", 
    "📁 Batch Prediction", 
    "📊 Pivot & Charts", 
    "ℹ️ About"
])

# ---------------- Tab 1: Predict ----------------
with tab1:
    st.markdown("## Enter customer details:")
    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.slider('Credit Score', 300, 900, 600)
        age = st.slider('Age', 18, 100, 40)
        tenure = st.slider('Tenure (years)', 0, 20, 5)

    with col2:
        balance = st.number_input('Account Balance', min_value=0.0, value=10000.0)
        num_of_products = st.selectbox('Number of Products', [1, 2, 3, 4])
        estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=50000.0)

    with col3:
        gender = st.selectbox('Gender', ['Male', 'Female'])
        geography = st.selectbox('Geography', ['France', 'Germany', 'Spain'])
        has_cr_card = st.radio('Has Credit Card?', ['Yes', 'No'], horizontal=True)
        is_active_member = st.radio('Active Member?', ['Yes', 'No'], horizontal=True)

    # Overflow error handling
    show_warning = False
    if estimated_salary > 1_000_000_000 or balance > 1_000_000_000:
        st.warning("🚨 Limit reached — please check your values.")
        show_warning = True
    elif estimated_salary > 1_000_000:
        st.warning("🚨 Value is too high – possible overflow in Estimated Salary")

    if st.button("🔍 Predict"):
        if show_warning:
            st.stop()

        input_dict = {
            'CreditScore': credit_score,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_of_products,
            'HasCrCard': 1 if has_cr_card == 'Yes' else 0,
            'IsActiveMember': 1 if is_active_member == 'Yes' else 0,
            'EstimatedSalary': estimated_salary,
            'Gender': 1 if gender == 'Male' else 0,
            'Geography_Germany': 0,
            'Geography_Spain': 0
        }

        if geography == 'Germany':
            input_dict['Geography_Germany'] = 1
        elif geography == 'Spain':
            input_dict['Geography_Spain'] = 1

        input_df = pd.DataFrame([input_dict]).reindex(columns=feature_names, fill_value=0)

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]
        stay_prob = 1 - prob

        st.markdown("---")
        col_pred, col_prob, col_anim = st.columns([1, 1, 1])

        with col_prob:
            if prob < 0.3:
                risk_level = "🟢 Low churn risk"
            elif prob < 0.7:
                risk_level = "🟠 Moderate churn risk"
            else:
                risk_level = "🔴 High churn risk"

            st.metric(label="Churn Probability", value=f"{prob:.2%}")
            st.metric(label="Stay Probability", value=f"{stay_prob:.2%}")
            st.markdown(f"**{risk_level}**")

        with col_pred:
            if prob < 0.3:
                st.success("✅ The customer is likely to stay.")
            else:
                 st.error("⚠️ The customer is likely to churn.")

        with col_anim:
            if churn_lottie:
                st_lottie(churn_lottie, height=120)

        if prob >= 0.3:
            st.markdown(f"### 🔔 Customer Status: {'Likely to churn' if pred == 1 else 'Uncertain'}")

            st.markdown("### 🧠 What might be causing the customer to churn?")

            contrib = input_df.iloc[0] * importances
            contrib_df = pd.DataFrame({'Feature': feature_names, 'Contribution': contrib})
            contrib_df['AbsContribution'] = contrib_df['Contribution'].abs()
            top_contrib_df = contrib_df.sort_values('AbsContribution', ascending=False).head(5)

            import plotly.express as px
            fig = px.bar(top_contrib_df, x='Feature', y='Contribution',
                         title='Top Factors Influencing Churn',
                         color='Contribution',
                         color_continuous_scale='RdBu',
                         template='plotly_white')
            fig.update_layout(xaxis_title='Feature', yaxis_title='Contribution to churn')
            st.plotly_chart(fig, use_container_width=True)

            top_features = top_contrib_df.sort_values('AbsContribution', ascending=False)['Feature'].tolist()

            explanation_parts = []
            suggestions = []

            for feature in top_features[:3]:
                if feature == 'Age':
                    explanation_parts.append("the customer's age is relatively high, which often correlates with churn")
                    suggestions.append("Offer loyalty benefits or personalized senior packages")
                elif feature == 'IsActiveMember':
                    explanation_parts.append("the customer is not an active member")
                    suggestions.append("Engage them with targeted campaigns or special offers")
                elif feature == 'Balance':
                    explanation_parts.append("the account balance is unusually high/low, which may indicate disengagement")
                    suggestions.append("Provide financial advice or special investment products")
                elif feature == 'CreditScore':
                    explanation_parts.append("the credit score is low, increasing churn risk")
                    suggestions.append("Offer credit-building tools or support")
                elif feature == 'NumOfProducts':
                    explanation_parts.append("the customer holds few products")
                    suggestions.append("Cross-sell or upsell additional products")
                elif feature == 'HasCrCard':
                    explanation_parts.append("the customer does not have a credit card")
                    suggestions.append("Offer a tailored credit card promotion")
                elif feature == 'EstimatedSalary':
                    explanation_parts.append("the estimated salary is low")
                    suggestions.append("Provide affordable products or financial wellness advice")
                elif feature in ['Geography_Germany', 'Geography_Spain']:
                    country = 'Germany' if 'Germany' in feature else 'Spain'
                    explanation_parts.append(f"customers from {country} tend to have higher churn risk")
                    suggestions.append(f"Tailor retention strategies specific to {country}")
                else:
                    explanation_parts.append(f"{feature} is contributing to churn risk")
                    suggestions.append("Consider general engagement strategies")

            explanation_text = "; ".join(explanation_parts)
            unique_suggestions = list(dict.fromkeys(suggestions))

            st.markdown(f"""
### 💡 Explanation
This customer is likely to churn because {explanation_text}.

### 🛡️ Ways to reduce churn risk
- {'\n- '.join(unique_suggestions)}
""")

# ---------------- Tab 2: Charts ----------------
import plotly.express as px

with tab2:
    st.markdown("### 🔧 Feature Importance (Interactive)")

    importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance')

    fig = px.bar(
        importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        color='Importance',
        color_continuous_scale='Blues',
        title='Feature Importance (Random Forest)',
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Tab 3: Batch Prediction ----------------
with tab3:
    st.markdown("### 📁 Upload CSV file to predict churn")
    st.info("CSV must have same features as model: CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Gender, Geography_Germany, Geography_Spain")
    uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        data = data.reindex(columns=feature_names, fill_value=0)

        preds = model.predict(data)
        probs = model.predict_proba(data)[:,1]

        result_df = data.copy()
        result_df['Churn_Prediction'] = preds
        result_df['Churn_Probability'] = probs

        st.dataframe(result_df.head())

        csv = result_df.to_csv(index=False).encode('utf-8')
        st.download_button("📅 Download Results", data=csv, file_name="batch_predictions.csv", mime='text/csv')

# ---------------- Tab 4: Pivot & Charts ----------------
import plotly.graph_objects as go

with tab4:
    st.markdown("## 📊 Pivot Table & Interactive Visualizations")

    @st.cache_data
    def load_data():
        df = pd.read_csv('data/processed/cleaned_featured.csv')
        return df

    df = load_data()

    st.markdown("### ✅ Data preview (top rows only)")
    st.dataframe(df.head(), use_container_width=True)

    df['CreditScoreGroup'] = pd.cut(df['CreditScore'], bins=[300,500,600,700,800,900], labels=['300-500','500-600','600-700','700-800','800-900'])
    df['AgeGroup'] = pd.cut(df['Age'], bins=[18,25,35,45,55,65,80], labels=['18-25','26-35','36-45','46-55','56-65','66-80'])

    st.markdown("## 🧩 Create Pivot Table")

    categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    low_cardinality_ints = [col for col in df.select_dtypes(include=['int']).columns if df[col].nunique() < 20]
    categorical_cols += low_cardinality_ints
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

    index_col = st.selectbox("Select Index (Row):", sorted(categorical_cols))
    values_col = st.selectbox("Select Values:", sorted(numeric_cols))
    agg_func = st.selectbox("Aggregation:", ['mean', 'sum', 'count'])

    if index_col and values_col:
        pivot_df = pd.pivot_table(df, index=index_col, values=values_col, aggfunc=agg_func).reset_index()

        st.markdown(f"### 📊 Pivot Table: {agg_func} of {values_col} by {index_col}")
        st.dataframe(pivot_df, use_container_width=True)

        st.markdown("## 📈 Interactive Visualizations")

        # Reordered charts:
        # 1. Pie chart
        fig_pie = px.pie(
            pivot_df,
            names=index_col,
            values=values_col,
            title=f"Distribution of {values_col} by {index_col}",
            hole=0.4
        )
        # ✅ Move legend to the left
        fig_pie.update_layout(
            height=550,         # 📏 Increase chart height
            width=750,
            legend=dict(
                orientation="v",       # vertical legend
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=-0.1,
                font=dict(
            size=27
        )                 # move further left; adjust as needed
            )
        )
        st.plotly_chart(fig_pie,use_container_width=True)
        # 2. Bar chart
        fig_bar = px.bar(
            pivot_df,
            x=index_col,
            y=values_col,
            title=f"{agg_func.capitalize()} of {values_col} by {index_col}",
            text_auto=True,
            color=values_col,
            color_continuous_scale='Blues'
        )
        fig_bar.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_bar, use_container_width=True)

# ---------------- Tab 5: About ----------------
with tab5:
    st.markdown("""
## ℹ️ About this App
Built with:
- **Streamlit** for UI
- **Scikit-learn** Random Forest model
- **Pandas, matplotlib** for data & charts
- Animated Lottie icons for fun!

**Author:** Aravind R 
                
**GitHub:** [link](#)
""")
    if churn_lottie:
        st_lottie(churn_lottie, height=150)
