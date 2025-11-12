# =====================================
# 💼 HR Attrition Prediction System (Professional Edition)
# =====================================

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# =====================================
# Streamlit Config
# =====================================
st.set_page_config(page_title="HR Attrition Prediction", layout="wide")

# =====================================
# Professional Blue Gradient Theme (Light + Dark)
# =====================================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #001f3f, #0074D9, #7FDBFF);
    background-attachment: fixed;
    color: white;
    font-family: 'Poppins', sans-serif;
}
.stApp {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #001f3f, #003366);
    color: white;
}
div[data-testid="stMarkdownContainer"] h1, h2, h3, h4 {
    color: #ffffff !important;
}
input, select, textarea {
    color: #000 !important;
}
.card {
    background-color: rgba(255, 255, 255, 0.1);
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
    backdrop-filter: blur(10px);
    margin-bottom: 25px;
}
.center-box {
    display: flex;
    justify-content: center;
    align-items: center;
    height: 100vh;
}
.login-box {
    background-color: rgba(255, 255, 255, 0.15);
    padding: 40px;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
    width: 400px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# User Authentication
# =====================================
USERS = {
    "admin": "admin123",
    "analyst": "analyst123",
    "intern": "intern123"
}

if 'authenticated' not in st.session_state:
    st.session_state['authenticated'] = False

if not st.session_state['authenticated']:
    st.markdown("<div class='center-box'>", unsafe_allow_html=True)
    with st.container():
        st.markdown("<div class='login-box'>", unsafe_allow_html=True)
        st.markdown("<h2>🔐 HR Attrition System Login</h2>", unsafe_allow_html=True)
        username = st.text_input("👤 Username")
        password = st.text_input("🔑 Password", type="password")
        if st.button("Login"):
            if username in USERS and USERS[username] == password:
                st.session_state['authenticated'] = True
                st.session_state['role'] = username
                st.success("✅ Login successful!")
                st.rerun()
            else:
                st.error("❌ Invalid username or password.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# =====================================
# Title Section
# =====================================
st.markdown("<h1 style='text-align:center;'>💼 HR Attrition Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:18px;'>AI-powered HR Analytics for Attrition Prediction & Workforce Insights</p>", unsafe_allow_html=True)
st.markdown("---")

# =====================================
# File Upload
# =====================================
with st.sidebar:
    st.header("📂 Upload HR Dataset")
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    st.info("Use IBM HR Attrition dataset for best results.")
    st.markdown("---")
    if st.button("🔒 Logout"):
        st.session_state['authenticated'] = False
        st.rerun()

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")
else:
    st.warning("⚠️ Please upload a dataset to proceed.")
    st.stop()

# =====================================
# Data Overview
# =====================================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📋 Dataset Overview")
st.dataframe(df.head())
st.write(f"**Rows:** {df.shape[0]} | **Columns:** {df.shape[1]}")
st.markdown("</div>", unsafe_allow_html=True)

# =====================================
# Preprocessing
# =====================================
df.dropna(inplace=True)
label = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = label.fit_transform(df[col])

# =====================================
# EDA Section (Enhanced)
# =====================================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📊 Exploratory Data Analysis (EDA)")

col1, col2 = st.columns(2)
with col1:
    fig = px.pie(df, names="Attrition", title="Attrition Distribution", color_discrete_sequence=px.colors.sequential.Blues)
    st.plotly_chart(fig, use_container_width=True)
with col2:
    if "Department" in df.columns:
        fig = px.bar(df, x="Department", color="Attrition", title="Attrition by Department", color_discrete_sequence=px.colors.sequential.Blues_r)
        st.plotly_chart(fig, use_container_width=True)

st.write("### 🔍 Correlation Heatmap")
corr = df.corr()
fig = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlation Heatmap", color_continuous_scale="Blues")
st.plotly_chart(fig, use_container_width=True)

# Extra Visualizations
col3, col4 = st.columns(2)
with col3:
    if "Age" in df.columns:
        fig = px.histogram(df, x="Age", color="Attrition", title="Attrition by Age", color_discrete_sequence=px.colors.sequential.Blues_r)
        st.plotly_chart(fig, use_container_width=True)
with col4:
    if "MonthlyIncome" in df.columns:
        fig = px.box(df, y="MonthlyIncome", color="Attrition", title="Income Distribution by Attrition", color_discrete_sequence=px.colors.sequential.Blues)
        st.plotly_chart(fig, use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# =====================================
# Model Training & Comparison
# =====================================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🤖 Model Training & Performance Comparison")

X = df.drop("Attrition", axis=1)
y = df["Attrition"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(probability=True)
}

results = []
best_model = None
best_acc = 0

for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Accuracy": round(acc * 100, 2)})
    if acc > best_acc:
        best_acc = acc
        best_model = clf

results_df = pd.DataFrame(results)
st.dataframe(results_df)
st.success(f"🏆 Best Model: **{results_df.loc[results_df['Accuracy'].idxmax(), 'Model']}** — Accuracy: {best_acc * 100:.2f}%")
st.markdown("</div>", unsafe_allow_html=True)

# =====================================
# Prediction Section
# =====================================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🔮 Employee Attrition Prediction")

sample = {}
for col in X.columns:
    sample[col] = st.number_input(f"Enter value for {col}", value=float(df[col].mean()))

input_data = pd.DataFrame([sample])
prediction = best_model.predict(input_data)

if prediction[0] == 1:
    st.error("⚠️ Employee likely to leave the company.")
    st.markdown("""
    ### 💡 Suggested HR Actions:
    - Offer mentorship and growth opportunities  
    - Improve work-life balance initiatives  
    - Review salary and promotion policies  
    """)
else:
    st.success("✅ Employee likely to stay with the company.")
    st.markdown("""
    ### 🌟 Suggested HR Actions:
    - Maintain recognition programs  
    - Continue training and engagement initiatives  
    """)

# Download Prediction Report
report_df = pd.DataFrame([sample])
report_df["Predicted Attrition"] = "Yes" if prediction[0] == 1 else "No"
csv = report_df.to_csv(index=False).encode('utf-8')
st.download_button("📥 Download Prediction Report", data=csv, file_name="hr_attrition_report.csv", mime="text/csv")
st.markdown("</div>", unsafe_allow_html=True)

# =====================================
# Save Trained Model
# =====================================
with st.sidebar:
    if st.button("💾 Save Trained Model"):
        joblib.dump(best_model, "hr_attrition_model.pkl")
        st.success("✅ Model saved successfully!")

st.markdown("<hr><p style='text-align:center;'>Developed by Data Science Enthusiast — HR Analytics Project 2025 🚀</p>", unsafe_allow_html=True)

