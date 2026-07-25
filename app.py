# ============================================================
# AI STUDENT PERFORMANCE PREDICTION SYSTEM
# Developed by: Shivam Chaurasia, Siddhant Singh, Shyamraj Singh
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------
st.set_page_config(
    page_title="AI Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------------
# LOAD DATA & MODELS
# --------------------------------------------------------
@st.cache_data
def load_data():
    try:
        return pd.read_csv("student_performance_realistic_5000.csv")
    except Exception:
        # Return dummy structure matching features to prevent crash if file missing
        return pd.DataFrame(columns=[
            "Attendance", "Previous_GPA", "Study_Hours_Per_Day", "Final_Result",
            "Stress_Level", "Screen_Time", "Parent_Education", "Family_Income",
            "Teacher_Feedback", "Sleep_Hours"
        ])

df = load_data()
df_is_empty = df.empty

try:
    model = joblib.load("model.pkl")
except Exception:
    model = None

try:
    scaler = joblib.load("scaler.pkl")
except Exception:
    scaler = None

try:
    encoders = joblib.load("label_encoders.pkl")
except Exception:
    encoders = None

# --------------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------------
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.main {background: #07152E;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f172a, #1e293b);}
section[data-testid="stSidebar"] * {color: white;}
.hero {
    padding: 25px;
    border-radius: 20px;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    box-shadow: 0 10px 25px rgba(0,0,0,.35);
    margin-bottom: 20px;
}
.hero h1 {color: white; font-size: 40px; font-weight: bold;}
.hero p {color: #f5f5f5; font-size: 18px;}
.card {
    background: #ffffff;
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0 6px 20px rgba(0,0,0,.12);
    margin-bottom: 15px;
    color: #000000;
}
.card h3 {color: #1e293b;}
.metric-card {
    background: linear-gradient(145deg, #ffffff, #f1f5f9);
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 5px 18px rgba(0,0,0,.15);
    transition: 0.3s;
}
.metric-card:hover {transform: translateY(-5px);}
.metric-title {font-size: 16px; color: #64748b; font-weight: 600;}
.metric-value {font-size: 34px; font-weight: bold; color: #2563eb;}
.team-card {
    background: linear-gradient(135deg, #0ea5e9, #3b82f6);
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    color: white;
    box-shadow: 0 8px 20px rgba(0,0,0,.20);
}
.result-pass {
    padding: 20px;
    background: #16a34a;
    border-radius: 15px;
    text-align: center;
    color: white;
    font-size: 30px;
    font-weight: bold;
}
.result-fail {
    padding: 20px;
    background: #dc2626;
    border-radius: 15px;
    text-align: center;
    color: white;
    font-size: 30px;
    font-weight: bold;
}
.stButton>button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    border: none;
    font-size: 18px;
    font-weight: bold;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
}
.stButton>button:hover {background: linear-gradient(90deg, #7c3aed, #2563eb);}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135755.png", width=120)
    st.markdown("## 🎓 AI Student Predictor")
    st.write("---")
    
    menu = st.radio(
        "Navigation",
        ["🏠 Home", "📊 Dashboard", "🤖 Prediction", "👨‍💻 Team", "ℹ About"]
    )
    st.write("---")
    st.markdown("### 👨‍💻 Group Members")
    st.success("✅ Shivam Chaurasia")
    st.success("✅ Siddhant Singh")
    st.success("✅ Shyamraj Singh")
    st.write("---")
    st.caption("Version 2.0")

# ============================================================
# HOME PAGE
# ============================================================
if menu == "🏠 Home":
    st.markdown("""
    <div class="hero">
        <h1>🎓 AI-Powered Student Performance Prediction System</h1>
        <p>Predict student academic performance using Artificial Intelligence, Machine Learning, and Data Analytics.</p>
    </div>
    """, unsafe_allow_html=True)

    if df_is_empty:
        st.warning("⚠️ student_performance_realistic_5000.csv not found. Showing demo placeholders.")
        total_students, avg_attendance, avg_gpa, avg_study = 0, 0.0, 0.0, 0.0
    else:
        total_students = len(df)
        avg_attendance = round(df["Attendance"].mean(), 1)
        avg_gpa = round(df["Previous_GPA"].mean(), 2)
        avg_study = round(df["Study_Hours_Per_Day"].mean(), 1)

    c1, c2, c3, c4 = st.columns(4)
    for col, title, val, unit in zip([c1, c2, c3, c4], ["Total Students", "Average GPA", "Attendance", "Study Hours"], [total_students, avg_gpa, avg_attendance, avg_study], ["", "", "%", " hrs"]):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-title">{title}</div><div class="metric-value">{val}{unit}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.divider()

    left, right = st.columns([2, 1])
    with left:
        st.markdown("""
        ## 📖 Project Overview
        The **AI Student Performance Prediction System** monitors student pass/fail risk indicators instantly.
        The system automatically flags key metrics such as attendance, study depth, assignment tracking, and systemic stressors to generate automated action paths.
        """)
    with right:
        st.info("### 🎯 Objectives")
        st.success("Early Risk Detection")
        st.success("Actionable Adjustments")

    st.divider()
    st.subheader("📂 Dataset Snapshot")
    st.dataframe(df.head(10), use_container_width=True, height=250)

# ============================================================
# DASHBOARD
# ============================================================
elif menu == "📊 Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>📊 Student Analytics Dashboard</h1>
        <p>Interactive visualization of behavioral metrics and core data metrics.</p>
    </div>
    """, unsafe_allow_html=True)

    if df_is_empty:
        st.error("Cannot load metrics dashboard metrics because the dataset file is missing.")
    else:
        total_students = len(df)
        avg_attendance = round(df["Attendance"].mean(), 1)
        avg_gpa = round(df["Previous_GPA"].mean(), 2)
        avg_hours = round(df["Study_Hours_Per_Day"].mean(), 1)
        
        pass_count = (df["Final_Result"] == "Pass").sum()
        pass_rate = round((pass_count / total_students) * 100, 1) if total_students > 0 else 0
        fail_rate = round(100 - pass_rate, 1)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Students", total_students)
        c2.metric("Attendance", f"{avg_attendance}%")
        c3.metric("Average GPA", avg_gpa)
        c4.metric("Study Hours", avg_hours)
        c5.metric("Pass Rate", f"{pass_rate}%")
        c6.metric("Fail Rate", f"{fail_rate}%")
        st.divider()

        # Row 1 Charts
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.histogram(df, x="Attendance", nbins=25, title="Attendance Distribution", color_discrete_sequence=["#2563eb"])
            fig1.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            fig2 = px.histogram(df, x="Previous_GPA", nbins=20, title="GPA Distribution", color_discrete_sequence=["#7c3aed"])
            fig2.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig2, use_container_width=True)

        # Row 2 Charts
        col3, col4 = st.columns(2)
        with col3:
            fig3 = px.pie(df, names="Final_Result", hole=0.55, title="Pass vs Fail Outcomes")
            fig3.update_layout(height=400)
            st.plotly_chart(fig3, use_container_width=True)
        with col4:
            fig4 = px.box(df, y="Study_Hours_Per_Day", color="Final_Result", title="Study Hours by Result Class")
            fig4.update_layout(height=400)
            st.plotly_chart(fig4, use_container_width=True)

        # Indented Advanced Analytics to keep logic running correctly
        st.divider()
        st.header("📈 Advanced Deep Dive Analytics")

        colA, colB = st.columns(2)
        with colA:
            stress_df = df["Stress_Level"].value_counts().reset_index()
            stress_df.columns = ["Stress_Level", "Count"]
            fig7 = px.bar(stress_df, x="Stress_Level", y="Count", color="Stress_Level", title="Stress Dispersion Tracker")
            st.plotly_chart(fig7, use_container_width=True)
        with colB:
            fig8 = px.histogram(df, x="Screen_Time", color="Final_Result", title="Screen Time Impact Check")
            st.plotly_chart(fig8, use_container_width=True)

        # Correlation Heatmap
        st.subheader("🔥 Numerical Correlation Matrix")
        numeric_df = df.select_dtypes(include=np.number)
        if not numeric_df.empty:
            corr = numeric_df.corr()
            heatmap = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r")
            st.plotly_chart(heatmap, use_container_width=True)

        # Filter Section
        st.subheader("🎯 Active Dataset Filter View")
        result_filter = st.multiselect("Select Target Groups", options=df["Final_Result"].unique().tolist(), default=df["Final_Result"].unique().tolist())
        filtered_df = df[df["Final_Result"].isin(result_filter)]
        st.dataframe(filtered_df.head(100), use_container_width=True, height=250)
        
        st.download_button("📥 Export Current Selection Layer", filtered_df.to_csv(index=False), "filtered_dataset.csv", "text/csv")

# ============================================================
# PREDICTION PAGE
# ============================================================
elif menu == "🤖 Prediction":
    st.markdown("""
    <div class="hero">
        <h1>🤖 AI Student Performance Predictor</h1>
        <p>Input execution profiles below to check immediate analytical evaluations.</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None or scaler is None or encoders is None:
        st.error("❌ Pre-trained components (model.pkl, scaler.pkl, label_encoders.pkl) are missing. Cannot process execution metrics.")
    else:
        left, right = st.columns([2, 1])
        
        with left:
            st.subheader("👨 Student Information Profile")
            c1, c2 = st.columns(2)
            with c1:
                gender = st.selectbox("Gender", encoders["Gender"].classes_)
                age = st.slider("Age Tracker", 15, 22, 18)
                attendance = st.slider("Realized Attendance (%)", 50, 100, 80)
                study_hours = st.slider("Daily Study Input (Hrs)", 1.0, 10.0, 4.0)
                gpa = st.slider("Baseline Previous GPA", 2.0, 4.0, 3.0)
                assignment = st.slider("Running Assignment Score Matrix", 30, 100, 70)
            with c2:
                quiz = st.slider("Quiz Assessment Scores", 30, 100, 70)
                sleep = st.slider("Sleep Baseline Hours", 3.0, 10.0, 7.0)
                screen = st.slider("Screen Allocations (Hours)", 1.0, 10.0, 4.0)
                absences = st.slider("Total Flagged Absences", 0, 25, 5)
                stress = st.selectbox("Identified Stress State", encoders["Stress_Level"].classes_)

            st.subheader("📚 Structural Environment Factors")
            a1, a2 = st.columns(2)
            with a1:
                participation = st.selectbox("Class Room Action Participation", encoders["Class_Participation"].classes_)
                extracurricular = st.selectbox("Extracurricular Engagement Level", encoders["Extracurricular"].classes_)
                internet = st.selectbox("Systemic Internet Access Status", encoders["Internet_Access"].classes_)
            with a2:
                parent = st.selectbox("Parent Education Level Profile", encoders["Parent_Education"].classes_)
                income = st.selectbox("Family Income Category Bracket", encoders["Family_Income"].classes_)
                teacher = st.selectbox("Aggregated Teacher Feedback String", encoders["Teacher_Feedback"].classes_)

            performance = st.selectbox("General Evaluation State", encoders["Performance"].classes_)
            
            predict_btn = st.button("🚀 Execute Classifier Diagnostics Evaluation")

        with right:
            st.markdown('<div class="card"><h3 style="text-align:center;">🎯 Diagnostic Framework</h3><hr><p><b>Core:</b> Random Forest Regulated Model Pipeline Integration</p></div>', unsafe_allow_html=True)

        if predict_btn:
            # Assembly array conversion securely
            input_data = pd.DataFrame([{
                "Student_ID": 1,
                "Gender": encoders["Gender"].transform([gender])[0],
                "Age": age,
                "Grade_Level": 0,
                "Attendance": attendance,
                "Study_Hours_Per_Day": study_hours,
                "Previous_GPA": gpa,
                "Midterm_Score": 70,
                "Assignment_Score": assignment,
                "Quiz_Score": quiz,
                "Final_Exam_Score": 70,
                "Class_Participation": encoders["Class_Participation"].transform([participation])[0],
                "Extracurricular": encoders["Extracurricular"].transform([extracurricular])[0],
                "Internet_Access": encoders["Internet_Access"].transform([internet])[0],
                "Parent_Education": encoders["Parent_Education"].transform([parent])[0],
                "Family_Income": encoders["Family_Income"].transform([income])[0],
                "Sleep_Hours": sleep,
                "Screen_Time": screen,
                "Stress_Level": encoders["Stress_Level"].transform([stress])[0],
                "Teacher_Feedback": encoders["Teacher_Feedback"].transform([teacher])[0],
                "Absences": absences,
                "Performance": encoders["Performance"].transform([performance])[0]
            }])

            scaled_data = scaler.transform(input_data)
            prediction = model.predict(scaled_data)[0]
            probability = model.predict_proba(scaled_data)[0]
            confidence = round(max(probability) * 100, 2)
            result = encoders["Final_Result"].inverse_transform([prediction])[0]

            st.divider()
            if result == "Pass":
                st.markdown(f'<div class="result-pass">🎉 CLASSIFICATION SIGNAL: PASS EXPECTED<br>Confidence Level: {confidence}%</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-fail">❌ CLASSIFICATION SIGNAL: FAIL RISK HIGHLIGHTED<br>Confidence Level: {confidence}%</div>', unsafe_allow_html=True)

            # Performance Score Math Calculation Lookups
            score = 0
            if attendance >= 75: score += 20
            if gpa >= 3: score += 20
            if study_hours >= 3: score += 20
            if sleep >= 6: score += 20
            if screen <= 5: score += 10
            if stress != "High": score += 10

            st.subheader("🎯 Heuristic Assessment Summary")
            st.progress(score / 100)
            st.metric("Internal Quality Rating Score", f"{score}/100")

# ============================================================
# TEAM PAGE
# ============================================================
elif menu == "👨‍💻 Team":
    st.markdown('<div class="hero"><h1>👨‍💻 Project Development Team</h1></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="team-card"><h3>Shivam Chaurasia</h3><hr><b>Team Leader</b></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="team-card"><h3>Siddhant Singh</h3><hr><b>Data Analysis</b></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="team-card"><h3>Shyamraj Singh</h3><hr><b>Feature Architecture</b></div>', unsafe_allow_html=True)

# ============================================================
# ABOUT PAGE
# ============================================================
elif menu == "ℹ About":
    st.markdown('<div class="hero"><h1>ℹ About This Academic Project</h1></div>', unsafe_allow_html=True)
    st.write("This platform evaluates critical student behaviors using predictive automation loops.")