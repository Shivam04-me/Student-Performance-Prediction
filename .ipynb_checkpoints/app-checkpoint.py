import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import numpy as np

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================
df = pd.read_csv("student_performance_realistic_5000.csv")

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("label_encoders.pkl")

# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>
.main {
    background-color: #0E1117;
    color: white;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 18px;
}

.metric-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("🎓 AI Student Predictor")

menu = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Dashboard", "🤖 Prediction", "ℹ About"]
)

# =====================================================
# HOME
# =====================================================
if menu == "🏠 Home":

    st.title("🎓 AI-Powered Student Performance Prediction System")

    st.image(
        "https://images.unsplash.com/photo-1523240795612-9a054b0db644?w=1200",
        use_container_width=True
    )

    st.markdown("""
    ## 📌 Project Overview

    This project predicts **student academic performance** using
    **Machine Learning (Random Forest Classifier)**.

    ### 🚀 Technologies Used
    - Python
    - Pandas
    - NumPy
    - Scikit-Learn
    - Plotly
    - Streamlit

    ### 🎯 Objectives
    - Predict Pass/Fail
    - Identify at-risk students
    - Analyze study patterns
    - Support educational decision-making
    """)

# =====================================================
# DASHBOARD
# =====================================================
elif menu == "📊 Dashboard":

    st.title("📊 Student Analytics Dashboard")

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))
    col2.metric("Average Attendance", f"{df['Attendance'].mean():.1f}%")
    col3.metric("Average GPA", f"{df['Previous_GPA'].mean():.2f}")
    col4.metric("Average Study Hours", f"{df['Study_Hours_Per_Day'].mean():.1f}")

    st.divider()

    # Row 1
    c1, c2 = st.columns(2)

    with c1:
        fig1 = px.histogram(
            df,
            x="Attendance",
            nbins=20,
            title="Attendance Distribution"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        fig2 = px.pie(
            df,
            names="Final_Result",
            title="Pass vs Fail Distribution"
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2
    c3, c4 = st.columns(2)

    with c3:
        fig3 = px.box(
            df,
            y="Study_Hours_Per_Day",
            title="Study Hours Distribution"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        fig4 = px.scatter(
            df,
            x="Attendance",
            y="Previous_GPA",
            color="Final_Result",
            title="Attendance vs GPA"
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Row 3
    c5, c6 = st.columns(2)

    with c5:
        fig5 = px.bar(
            df["Stress_Level"].value_counts().reset_index(),
            x="Stress_Level",
            y="count",
            title="Stress Level Distribution"
        )
        st.plotly_chart(fig5, use_container_width=True)

    with c6:
        fig6 = px.histogram(
            df,
            x="Screen_Time",
            title="Screen Time Distribution"
        )
        st.plotly_chart(fig6, use_container_width=True)

# =====================================================
# PREDICTION
# =====================================================
elif menu == "🤖 Prediction":

    st.title("🤖 Student Performance Prediction")

    st.markdown("### Enter Student Details")

    # Input columns
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            encoders["Gender"].classes_
        )

        age = st.slider("Age", 15, 22, 18)

        attendance = st.slider(
            "Attendance (%)",
            50, 100, 80
        )

        study_hours = st.slider(
            "Study Hours Per Day",
            1.0, 8.0, 4.0
        )

        gpa = st.slider(
            "Previous GPA",
            2.0, 4.0, 3.0
        )

        assignment = st.slider(
            "Assignment Score",
            35, 100, 70
        )

    with col2:
        quiz = st.slider(
            "Quiz Score",
            30, 100, 70
        )

        sleep = st.slider(
            "Sleep Hours",
            4.0, 9.0, 7.0
        )

        screen = st.slider(
            "Screen Time",
            1.0, 8.0, 3.0
        )

        absences = st.slider(
            "Absences",
            0, 20, 5
        )

        stress = st.selectbox(
            "Stress Level",
            encoders["Stress_Level"].classes_
        )

    # Additional inputs
    participation = st.selectbox(
        "Class Participation",
        encoders["Class_Participation"].classes_
    )

    extracurricular = st.selectbox(
        "Extracurricular Activities",
        encoders["Extracurricular"].classes_
    )

    internet = st.selectbox(
        "Internet Access",
        encoders["Internet_Access"].classes_
    )

    parent = st.selectbox(
        "Parent Education",
        encoders["Parent_Education"].classes_
    )

    income = st.selectbox(
        "Family Income",
        encoders["Family_Income"].classes_
    )

    teacher = st.selectbox(
        "Teacher Feedback",
        encoders["Teacher_Feedback"].classes_
    )

    performance = st.selectbox(
        "Current Performance",
        encoders["Performance"].classes_
    )

    # Prediction button
    if st.button("🔮 Predict Performance"):

        # Create input dataframe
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

        # Scale input
        scaled_data = scaler.transform(input_data)

        # Predict
        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)

        confidence = np.max(probability) * 100

        result = encoders["Final_Result"].inverse_transform([prediction])[0]

        st.divider()

        # Result display
        if result == "Pass":
            st.success(f"🎉 Prediction: {result}")
        else:
            st.error(f"⚠ Prediction: {result}")

        st.info(f"📈 Confidence: {confidence:.2f}%")

        # Recommendations
        st.markdown("### 💡 AI Recommendations")

        recommendations = []

        if attendance < 75:
            recommendations.append("Improve attendance above 75%")

        if study_hours < 3:
            recommendations.append("Increase daily study time to at least 3-4 hours")

        if sleep < 6:
            recommendations.append("Maintain 6-8 hours of sleep")

        if screen > 5:
            recommendations.append("Reduce non-academic screen time")

        if stress == "High":
            recommendations.append("Practice stress management techniques")

        if len(recommendations) == 0:
            st.success("Excellent! The student shows strong academic indicators.")
        else:
            for rec in recommendations:
                st.write(f"• {rec}")

# =====================================================
# ABOUT
# =====================================================
else:

    st.title("ℹ About This Project")

    st.markdown("""
    ## 🎓 Internship Final Project

    **Project:** AI-Powered Student Performance Prediction System

    **Domain:** Data Science, Artificial Intelligence & Machine Learning

    ### 🔬 Machine Learning Model
    - Random Forest Classifier
    - Feature Scaling with StandardScaler
    - Label Encoding for categorical variables

    ### 📊 Dataset
    - 5,000 student records
    - 23 features
    - Realistic educational patterns

    ### 🚀 Key Features
    - Interactive Dashboard
    - Real-time Prediction
    - Confidence Score
    - AI-based Recommendations
    - Beautiful Streamlit UI

    ### 👨‍💻 Developed By
    **Shivam Chaurasia**

    **B.Tech CSE | Data Science & AI Internship**
    """)