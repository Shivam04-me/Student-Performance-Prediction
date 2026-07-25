# ============================================================
# AI STUDENT PERFORMANCE PREDICTION SYSTEM
# Developed by
# Shivam Chaurasia
# Siddhant Singh
# Shyamraj Singh
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
# LOAD DATA
# --------------------------------------------------------

@st.cache_data
def load_data():
    try:
        return pd.read_csv("student_performance_realistic_5000.csv")
    except Exception:
        st.warning("Dataset file not found. Loading empty sample data.")
        return pd.DataFrame()

df = load_data()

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

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

.main{
background:#07152E;
}

[data-testid="stSidebar"]{
background:linear-gradient(180deg,#0f172a,#1e293b);
}

section[data-testid="stSidebar"] *{
color:white;
}

.hero{
padding:25px;
border-radius:20px;
background:linear-gradient(135deg,#2563eb,#7c3aed);
box-shadow:0 10px 25px rgba(0,0,0,.35);
margin-bottom:20px;
}

.hero h1{
color:white;
font-size:40px;
font-weight:bold;
}

.hero p{
color:#f5f5f5;
font-size:18px;
}

.card{
background:#ffffff;
padding:20px;
border-radius:18px;
box-shadow:0 6px 20px rgba(0,0,0,.12);
margin-bottom:15px;
}

.metric-card{

background:linear-gradient(145deg,#ffffff,#f1f5f9);

padding:20px;

border-radius:18px;

text-align:center;

box-shadow:0 5px 18px rgba(0,0,0,.15);

transition:0.3s;

}

.metric-card:hover{

transform:translateY(-5px);

}

.metric-title{

font-size:16px;

color:#64748b;

font-weight:600;

}

.metric-value{

font-size:34px;

font-weight:bold;

color:#2563eb;

}

.team-card{

background:linear-gradient(135deg,#0ea5e9,#3b82f6);

padding:20px;

border-radius:18px;

text-align:center;

color:white;

box-shadow:0 8px 20px rgba(0,0,0,.20);

}

.result-pass{

padding:20px;

background:#16a34a;

border-radius:15px;

text-align:center;

color:white;

font-size:30px;

font-weight:bold;

}

.result-fail{

padding:20px;

background:#dc2626;

border-radius:15px;

text-align:center;

color:white;

font-size:30px;

font-weight:bold;

}

.stButton>button{

width:100%;

height:55px;

border-radius:12px;

border:none;

font-size:18px;

font-weight:bold;

background:linear-gradient(90deg,#2563eb,#7c3aed);

color:white;

}

.stButton>button:hover{

background:linear-gradient(90deg,#7c3aed,#2563eb);

}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/3135/3135755.png",
        width=120
    )

    st.markdown("## 🎓 AI Student Predictor")

    st.write("---")

    menu = st.radio(

        "Navigation",

        [

            "🏠 Home",

            "📊 Dashboard",

            "🤖 Prediction",

            "👨‍💻 Team",

            "ℹ About"

        ]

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

    # Hero Section
    st.markdown("""
    <div class="hero">
        <h1>🎓 AI-Powered Student Performance Prediction System</h1>
        <p>
        Predict student academic performance using Artificial Intelligence,
        Machine Learning, and Data Analytics with an interactive dashboard.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # -------------------------------------------------------
    # Quick Statistics
    # -------------------------------------------------------

    total_students = len(df)
    avg_attendance = round(df["Attendance"].mean(),1)
    avg_gpa = round(df["Previous_GPA"].mean(),2)
    avg_study = round(df["Study_Hours_Per_Day"].mean(),1)

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Students</div>
            <div class="metric-value">{total_students}</div>
        </div>
        """,unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Average GPA</div>
            <div class="metric-value">{avg_gpa}</div>
        </div>
        """,unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Attendance</div>
            <div class="metric-value">{avg_attendance}%</div>
        </div>
        """,unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Study Hours</div>
            <div class="metric-value">{avg_study}</div>
        </div>
        """,unsafe_allow_html=True)

    st.write("")
    st.divider()

    # -------------------------------------------------------
    # About Project
    # -------------------------------------------------------

    left,right = st.columns([2,1])

    with left:

        st.markdown("""
        ## 📖 Project Overview

        The **AI Student Performance Prediction System**
        is a Machine Learning project developed to predict
        whether a student is likely to **Pass or Fail**
        based on academic, personal and behavioural factors.

        The model analyses multiple parameters including:

        ✔ Attendance

        ✔ Previous GPA

        ✔ Study Hours

        ✔ Assignment Scores

        ✔ Quiz Performance

        ✔ Sleep Hours

        ✔ Screen Time

        ✔ Stress Level

        ✔ Family Background

        ✔ Teacher Feedback

        and many more...

        The application provides intelligent recommendations
        to help students improve their academic performance.
        """)

    with right:

        st.info("### 🎯 Main Objective")

        st.success("Predict Student Performance")

        st.success("Identify At-Risk Students")

        st.success("Provide AI Recommendations")

        st.success("Visualize Student Analytics")

        st.success("Support Educational Decisions")

    st.divider()

    # -------------------------------------------------------
    # Technologies
    # -------------------------------------------------------

    st.subheader("⚙ Technologies Used")

    t1,t2,t3 = st.columns(3)

    with t1:

        st.markdown("""
        <div class="card">
        <h3>🐍 Programming</h3>

        • Python

        • Pandas

        • NumPy

        • Joblib
        </div>
        """,unsafe_allow_html=True)

    with t2:

        st.markdown("""
        <div class="card">
        <h3>🤖 Machine Learning</h3>

        • Scikit-Learn

        • Random Forest

        • Label Encoding

        • StandardScaler
        </div>
        """,unsafe_allow_html=True)

    with t3:

        st.markdown("""
        <div class="card">
        <h3>📊 Visualization</h3>

        • Streamlit

        • Plotly

        • Interactive Dashboard

        • Real-Time Prediction
        </div>
        """,unsafe_allow_html=True)

    st.divider()

    # -------------------------------------------------------
    # Features
    # -------------------------------------------------------

    st.subheader("🚀 Key Features")

    f1,f2,f3 = st.columns(3)

    with f1:

        st.markdown("""
        <div class="card">
        <h3>📈 Analytics Dashboard</h3>

        Interactive charts for attendance,
        GPA, study hours, stress level
        and student insights.
        </div>
        """,unsafe_allow_html=True)

    with f2:

        st.markdown("""
        <div class="card">
        <h3>🤖 AI Prediction</h3>

        Predict Pass or Fail instantly
        using Machine Learning.
        </div>
        """,unsafe_allow_html=True)

    with f3:

        st.markdown("""
        <div class="card">
        <h3>💡 Recommendations</h3>

        Personalized suggestions
        generated according to
        student performance.
        </div>
        """,unsafe_allow_html=True)

    st.divider()

    # -------------------------------------------------------
    # Dataset Summary
    # -------------------------------------------------------

    st.subheader("📂 Dataset Summary")

    d1,d2 = st.columns([1,2])

    with d1:

        st.metric("Rows", df.shape[0])

        st.metric("Columns", df.shape[1])

        st.metric("Missing Values", int(df.isnull().sum().sum()))

    with d2:

        st.dataframe(
            df.head(10),
            use_container_width=True,
            height=350
        )

    st.divider()

    # -------------------------------------------------------
    # Footer
    # -------------------------------------------------------

    st.markdown("""
    <div style='text-align:center;
                padding:20px;
                border-radius:15px;
                background:linear-gradient(90deg,#2563eb,#7c3aed);
                color:white;'>

    <h3>🎓 AI Student Performance Prediction System</h3>

    <h4>Developed By</h4>

    👨‍💻 Shivam Chaurasia &nbsp; | &nbsp;
    👨‍💻 Siddhant Singh &nbsp; | &nbsp;
    👨‍💻 Shyamraj Singh

    </div>
    """, unsafe_allow_html=True)
    # ============================================================
# DASHBOARD
# ============================================================

elif menu == "📊 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>📊 Student Analytics Dashboard</h1>
        <p>
        Interactive visualization of student academic performance,
        attendance, GPA, study habits and lifestyle factors.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # =====================================================
    # KPI METRICS
    # =====================================================

    total_students = len(df)
    avg_attendance = round(df["Attendance"].mean(),1)
    avg_gpa = round(df["Previous_GPA"].mean(),2)
    avg_hours = round(df["Study_Hours_Per_Day"].mean(),1)

    pass_rate = round(
        (df["Final_Result"]=="Pass").sum()/len(df)*100,
        1
    )

    fail_rate = round(
        (df["Final_Result"]=="Fail").sum()/len(df)*100,
        1
    )

    c1,c2,c3,c4,c5,c6 = st.columns(6)

    with c1:
        st.metric("Students",total_students)

    with c2:
        st.metric("Attendance",f"{avg_attendance}%")

    with c3:
        st.metric("Average GPA",avg_gpa)

    with c4:
        st.metric("Study Hours",avg_hours)

    with c5:
        st.metric("Pass Rate",f"{pass_rate}%")

    with c6:
        st.metric("Fail Rate",f"{fail_rate}%")

    st.divider()

    # =====================================================
    # ROW 1
    # =====================================================

    col1,col2 = st.columns(2)

    with col1:

        fig1 = px.histogram(
            df,
            x="Attendance",
            nbins=25,
            title="Attendance Distribution",
            color_discrete_sequence=["#2563eb"]
        )

        fig1.update_layout(
            template="plotly_white",
            height=420
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        fig2 = px.histogram(
            df,
            x="Previous_GPA",
            nbins=20,
            title="GPA Distribution",
            color_discrete_sequence=["#7c3aed"]
        )

        fig2.update_layout(
            template="plotly_white",
            height=420
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # =====================================================
    # ROW 2
    # =====================================================

    col3,col4 = st.columns(2)

    with col3:

        fig3 = px.pie(
            df,
            names="Final_Result",
            hole=0.55,
            title="Pass vs Fail"
        )

        fig3.update_layout(height=420)

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

    with col4:

        fig4 = px.box(
            df,
            y="Study_Hours_Per_Day",
            color="Final_Result",
            title="Study Hours by Result"
        )

        fig4.update_layout(height=420)

        st.plotly_chart(
            fig4,
            use_container_width=True
        )

    # =====================================================
    # ROW 3
    # =====================================================

    col5,col6 = st.columns(2)

    with col5:

        fig5 = px.scatter(
            df,
            x="Attendance",
            y="Previous_GPA",
            color="Final_Result",
            size="Study_Hours_Per_Day",
            hover_data=["Stress_Level"],
            title="Attendance vs GPA"
        )

        fig5.update_layout(height=450)

        st.plotly_chart(
            fig5,
            use_container_width=True
        )

    with col6:

        fig6 = px.histogram(
            df,
            x="Study_Hours_Per_Day",
            color="Final_Result",
            marginal="box",
            title="Study Hours Distribution"
        )

        fig6.update_layout(height=450)

        st.plotly_chart(
            fig6,
            use_container_width=True
        )

    st.divider()

    # =====================================================
    # QUICK INSIGHTS
    # =====================================================

    st.subheader("📌 Dashboard Insights")

    left,right = st.columns(2)

    with left:

        st.success(f"""
✅ Total Students : **{total_students}**

✅ Average Attendance : **{avg_attendance}%**

✅ Average GPA : **{avg_gpa}**

✅ Average Study Hours : **{avg_hours} hrs/day**
""")

    with right:

        st.info(f"""
🎯 Pass Percentage : **{pass_rate}%**

⚠ Fail Percentage : **{fail_rate}%**

📚 Machine Learning Model : **Random Forest**

📊 Dataset Size : **{df.shape[0]} Records**
""")

    st.divider()

    st.markdown(
        "<h3 style='text-align:center;'>📈 More Advanced Visualizations Coming Below</h3>",
        unsafe_allow_html=True
    )
    # ============================================================
# ADVANCED ANALYTICS
# ============================================================

st.header("📈 Advanced Analytics")

# -----------------------------------------
# Row 1
# -----------------------------------------

col1, col2 = st.columns(2)

with col1:

    stress_df = (
        df["Stress_Level"]
        .value_counts()
        .reset_index()
    )

    stress_df.columns = ["Stress_Level", "Count"]

    fig7 = px.bar(
        stress_df,
        x="Stress_Level",
        y="Count",
        color="Stress_Level",
        title="Stress Level Distribution",
        text="Count"
    )

    fig7.update_layout(
        template="plotly_white",
        height=430
    )

    st.plotly_chart(
        fig7,
        use_container_width=True
    )

with col2:

    fig8 = px.histogram(
        df,
        x="Screen_Time",
        nbins=20,
        color="Final_Result",
        title="Screen Time Distribution"
    )

    fig8.update_layout(
        template="plotly_white",
        height=430
    )

    st.plotly_chart(
        fig8,
        use_container_width=True
    )

# -----------------------------------------
# Row 2
# -----------------------------------------

col3, col4 = st.columns(2)

with col3:

    parent_df = (
        df.groupby("Parent_Education")["Previous_GPA"]
        .mean()
        .reset_index()
    )

    fig9 = px.bar(
        parent_df,
        x="Parent_Education",
        y="Previous_GPA",
        color="Previous_GPA",
        title="Average GPA by Parent Education",
        text_auto=".2f"
    )

    fig9.update_layout(height=430)

    st.plotly_chart(
        fig9,
        use_container_width=True
    )

with col4:

    income_df = (
        df.groupby("Family_Income")["Attendance"]
        .mean()
        .reset_index()
    )

    fig10 = px.bar(
        income_df,
        x="Family_Income",
        y="Attendance",
        color="Attendance",
        title="Attendance by Family Income",
        text_auto=".1f"
    )

    fig10.update_layout(height=430)

    st.plotly_chart(
        fig10,
        use_container_width=True
    )

# -----------------------------------------
# Row 3
# -----------------------------------------

col5, col6 = st.columns(2)

with col5:

    teacher_df = (
        df.groupby("Teacher_Feedback")["Previous_GPA"]
        .mean()
        .reset_index()
    )

    fig11 = px.bar(
        teacher_df,
        x="Teacher_Feedback",
        y="Previous_GPA",
        color="Previous_GPA",
        title="Teacher Feedback vs GPA",
        text_auto=".2f"
    )

    fig11.update_layout(height=430)

    st.plotly_chart(
        fig11,
        use_container_width=True
    )

with col6:

    fig12 = px.scatter(
        df,
        x="Sleep_Hours",
        y="Study_Hours_Per_Day",
        color="Final_Result",
        size="Attendance",
        hover_data=["Previous_GPA"],
        title="Sleep Hours vs Study Hours"
    )

    fig12.update_layout(height=430)

    st.plotly_chart(
        fig12,
        use_container_width=True
    )

# ============================================================
# CORRELATION HEATMAP
# ============================================================

st.divider()

st.subheader("🔥 Correlation Heatmap")

numeric_df = df.select_dtypes(include=np.number)

corr = numeric_df.corr()

heatmap = px.imshow(
    corr,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdBu_r",
    title="Feature Correlation Matrix"
)

heatmap.update_layout(height=700)

st.plotly_chart(
    heatmap,
    use_container_width=True
)

# ============================================================
# TOP PERFORMERS
# ============================================================

st.divider()

st.subheader("🏆 Top Performing Students")

top_students = df.sort_values(
    "Previous_GPA",
    ascending=False
).head(10)

st.dataframe(
    top_students,
    use_container_width=True,
    height=350
)

# ============================================================
# DASHBOARD FILTER
# ============================================================

st.divider()

st.subheader("🎯 Interactive Dataset Filter")

result_filter = st.multiselect(
    "Select Final Result",
    options=df["Final_Result"].unique(),
    default=df["Final_Result"].unique()
)

filtered_df = df[
    df["Final_Result"].isin(result_filter)
]

st.write("Filtered Dataset")

st.dataframe(
    filtered_df,
    use_container_width=True,
    height=300
)

# ============================================================
# DOWNLOAD CSV
# ============================================================

csv = filtered_df.to_csv(index=False)

st.download_button(
    "📥 Download Filtered Dataset",
    csv,
    file_name="student_dataset.csv",
    mime="text/csv"
)
# ============================================================
# PREDICTION PAGE
# ============================================================

elif menu == "🤖 Prediction":

    st.markdown("""
    <div class="hero">
        <h1>🤖 AI Student Performance Predictor</h1>
        <p>
        Enter student information below and let Artificial Intelligence
        predict the student's final academic performance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([2,1])

    # =====================================================
    # INPUT SECTION
    # =====================================================

    with left:

        st.subheader("👨 Student Information")

        c1, c2 = st.columns(2)

        with c1:

            gender = st.selectbox(
                "Gender",
                encoders["Gender"].classes_
            )

            age = st.slider(
                "Age",
                15,
                22,
                18
            )

            attendance = st.slider(
                "Attendance (%)",
                50,
                100,
                80
            )

            study_hours = st.slider(
                "Study Hours / Day",
                1.0,
                10.0,
                4.0
            )

            gpa = st.slider(
                "Previous GPA",
                2.0,
                4.0,
                3.0
            )

            assignment = st.slider(
                "Assignment Score",
                30,
                100,
                70
            )

        with c2:

            quiz = st.slider(
                "Quiz Score",
                30,
                100,
                70
            )

            sleep = st.slider(
                "Sleep Hours",
                3.0,
                10.0,
                7.0
            )

            screen = st.slider(
                "Screen Time",
                1.0,
                10.0,
                4.0
            )

            absences = st.slider(
                "Absences",
                0,
                25,
                5
            )

            stress = st.selectbox(
                "Stress Level",
                encoders["Stress_Level"].classes_
            )

        st.divider()

        st.subheader("📚 Academic Details")

        a1, a2 = st.columns(2)

        with a1:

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

        with a2:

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

        st.write("")

        predict_btn = st.button(
            "🚀 Predict Student Performance"
        )

    # =====================================================
    # RIGHT PANEL
    # =====================================================

    with right:

        st.markdown("""
        <div class="card">
        <h2 style="text-align:center;">
        🎯 AI Prediction Panel
        </h2>

        <hr>

        <h4>Prediction Model</h4>

        ✅ Random Forest Classifier

        <br>

        <h4>Dataset</h4>

        ✅ 5000 Student Records

        <br>

        <h4>Features Used</h4>

        ✅ 22 Features

        <br>

        <h4>Prediction Output</h4>

        ✔ Pass / Fail

        ✔ Confidence Score

        ✔ AI Recommendations

        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.info("""
### 💡 Tips

✔ Attendance above **75%**

✔ GPA above **3.0**

✔ Study 3-5 hours daily

✔ Sleep 6-8 hours

✔ Reduce screen time

✔ Complete assignments regularly
""")

        st.success("""
### 📈 Benefits

• Early Risk Detection

• Academic Monitoring

• Personalized Suggestions

• Better Decision Making

• AI Powered Insights
""")

        st.warning("""
### ⚡ Machine Learning

Model :
Random Forest Classifier

Scaling :
StandardScaler

Encoding :
Label Encoder
""")

    st.divider()

    st.markdown("""
<center>

### 🤖 Ready to Predict?

Click the **Predict Student Performance** button to generate
the AI prediction and recommendations.

</center>
""", unsafe_allow_html=True)
        # ===============================================
        # CREATE INPUT DATAFRAME
        # ===============================================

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

            "Class_Participation":
            encoders["Class_Participation"].transform([participation])[0],

            "Extracurricular":
            encoders["Extracurricular"].transform([extracurricular])[0],

            "Internet_Access":
            encoders["Internet_Access"].transform([internet])[0],

            "Parent_Education":
            encoders["Parent_Education"].transform([parent])[0],

            "Family_Income":
            encoders["Family_Income"].transform([income])[0],

            "Sleep_Hours": sleep,

            "Screen_Time": screen,

            "Stress_Level":
            encoders["Stress_Level"].transform([stress])[0],

            "Teacher_Feedback":
            encoders["Teacher_Feedback"].transform([teacher])[0],

            "Absences": absences,

            "Performance":
            encoders["Performance"].transform([performance])[0]

        }])

        # ===============================================
        # SCALE DATA
        # ===============================================

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(scaled_data)[0]

        probability = model.predict_proba(scaled_data)[0]

        confidence = round(max(probability) * 100, 2)

        result = encoders["Final_Result"].inverse_transform([prediction])[0]

        st.divider()

        # ===============================================
        # RESULT CARD
        # ===============================================

        if result == "Pass":

            st.markdown(f"""
            <div class="result-pass">

            🎉 STUDENT WILL PASS

            <br><br>

            Confidence : {confidence}%

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-fail">

            ❌ STUDENT MAY FAIL

            <br><br>

            Confidence : {confidence}%

            </div>
            """, unsafe_allow_html=True)

        st.write("")

        # ===============================================
        # CONFIDENCE GAUGE
        # ===============================================

        gauge = go.Figure(go.Indicator(

            mode="gauge+number",

            value=confidence,

            title={'text':"Prediction Confidence"},

            gauge={

                'axis':{'range':[0,100]},

                'bar':{'color':"#2563eb"},

                'steps':[

                    {'range':[0,40],'color':'#ffcccc'},

                    {'range':[40,70],'color':'#ffe599'},

                    {'range':[70,100],'color':'#b6fcb6'}

                ]

            }

        ))

        gauge.update_layout(height=350)

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        # ===============================================
        # PROBABILITY CHART
        # ===============================================

        prob_df = pd.DataFrame({

            "Result":["Fail","Pass"],

            "Probability":[
                probability[0]*100,
                probability[1]*100
            ]

        })

        fig = px.bar(

            prob_df,

            x="Result",

            y="Probability",

            color="Result",

            text_auto=".2f",

            title="Prediction Probability"

        )

        fig.update_layout(height=420)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ===============================================
        # PERFORMANCE SCORE
        # ===============================================

        score = 0

        if attendance >= 75:
            score += 20

        if gpa >= 3:
            score += 20

        if study_hours >= 3:
            score += 20

        if sleep >= 6:
            score += 20

        if screen <= 5:
            score += 10

        if stress != "High":
            score += 10

        st.subheader("🎯 Student Performance Score")

        st.progress(score/100)

        st.metric(
            "Overall Score",
            f"{score}/100"
        )

        # ===============================================
        # AI RECOMMENDATIONS
        # ===============================================

        st.subheader("💡 AI Recommendations")

        recommendations=[]

        if attendance<75:
            recommendations.append(
                "✔ Improve attendance above 75%."
            )

        if study_hours<3:
            recommendations.append(
                "✔ Study at least 3-4 hours daily."
            )

        if gpa<3:
            recommendations.append(
                "✔ Improve previous GPA."
            )

        if assignment<60:
            recommendations.append(
                "✔ Submit assignments on time."
            )

        if quiz<60:
            recommendations.append(
                "✔ Practice more for quizzes."
            )

        if sleep<6:
            recommendations.append(
                "✔ Sleep at least 6-8 hours."
            )

        if screen>5:
            recommendations.append(
                "✔ Reduce mobile and social media usage."
            )

        if stress=="High":
            recommendations.append(
                "✔ Practice meditation and stress management."
            )

        if absences>8:
            recommendations.append(
                "✔ Avoid unnecessary absences."
            )

        if len(recommendations)==0:

            st.success(
                "🎉 Excellent! Student has very strong academic indicators."
            )

        else:

            for item in recommendations:

                st.info(item)

        # ===============================================
        # INPUT SUMMARY
        # ===============================================

        st.divider()

        st.subheader("📋 Student Summary")

        summary = pd.DataFrame({

            "Parameter":[

                "Attendance",

                "Study Hours",

                "Previous GPA",

                "Assignment",

                "Quiz",

                "Sleep",

                "Screen Time",

                "Stress",

                "Absences"

            ],

            "Value":[

                attendance,

                study_hours,

                gpa,

                assignment,

                quiz,

                sleep,

                screen,

                stress,

                absences

            ]

        })

        st.dataframe(
            summary,
            use_container_width=True
        )

        # ===============================================
        # DOWNLOAD REPORT
        # ===============================================

        report = summary.to_csv(index=False)

        st.download_button(

            "📥 Download Prediction Report",

            report,

            file_name="student_prediction_report.csv",

            mime="text/csv"

        )
# ============================================================
# TEAM PAGE
# ============================================================

elif menu == "👨‍💻 Team":

    st.markdown("""
    <div class="hero">
        <h1>👨‍💻 Project Development Team</h1>
        <p>
        AI-Powered Student Performance Prediction System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("## 🎓 Project Information")

    info1, info2, info3 = st.columns(3)

    with info1:
        st.metric("Project", "Student Performance")

    with info2:
        st.metric("Machine Learning", "Random Forest")

    with info3:
        st.metric("Dataset", "5000 Records")

    st.divider()

    # =====================================================
    # TEAM MEMBERS
    # =====================================================

    st.subheader("👥 Group Members")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="team-card">

        <h2>👨‍💻</h2>

        <h3>Shivam Chaurasia</h3>

        <hr>

        <b>Team Leader</b>

        <br><br>

        ✔ Machine Learning

        <br>

        ✔ Streamlit Development

        <br>

        ✔ Dashboard Design

        <br>

        ✔ Model Integration

        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="team-card">

        <h2>👨‍💻</h2>

        <h3>Siddhant Singh</h3>

        <hr>

        <b>Team Member</b>

        <br><br>

        ✔ Data Collection

        <br>

        ✔ Data Analysis

        <br>

        ✔ Documentation

        <br>

        ✔ Testing

        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="team-card">

        <h2>👨‍💻</h2>

        <h3>Shyamraj Singh</h3>

        <hr>

        <b>Team Member</b>

        <br><br>

        ✔ Research

        <br>

        ✔ Feature Engineering

        <br>

        ✔ Report Preparation

        <br>

        ✔ Project Support

        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # =====================================================
    # TECHNOLOGY STACK
    # =====================================================

    st.subheader("🛠 Technology Stack")

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        st.success("🐍 Python")

    with tech2:
        st.success("🤖 Scikit-Learn")

    with tech3:
        st.success("📊 Plotly")

    with tech4:
        st.success("🎨 Streamlit")

    st.divider()

    # =====================================================
    # PROJECT FEATURES
    # =====================================================

    st.subheader("🚀 Project Features")

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
### 📊 Dashboard

✔ Interactive Charts

✔ Student Analytics

✔ Data Visualization

✔ KPI Cards

✔ Heatmap
""")

    with col2:

        st.success("""
### 🤖 AI Prediction

✔ Random Forest Model

✔ Confidence Score

✔ Smart Recommendations

✔ Performance Score

✔ Download Report
""")

    st.divider()

    # =====================================================
    # PROJECT TIMELINE
    # =====================================================

    st.subheader("📅 Project Workflow")

    st.markdown("""
✅ Problem Identification

⬇

✅ Data Collection

⬇

✅ Data Cleaning

⬇

✅ Feature Engineering

⬇

✅ Model Training

⬇

✅ Streamlit Dashboard

⬇

✅ Testing

⬇

✅ Deployment
""")

    st.divider()

    # =====================================================
    # FOOTER
    # =====================================================

    st.markdown("""
    <div style="
    background:linear-gradient(135deg,#2563eb,#7c3aed);
    padding:30px;
    border-radius:20px;
    text-align:center;
    color:white;
    ">

    <h2>🎓 AI Student Performance Prediction System</h2>

    <h3>Developed By</h3>

    <h4>
    👨‍💻 Shivam Chaurasia <br><br>

    👨‍💻 Siddhant Singh <br><br>

    👨‍💻 Shyamraj Singh
    </h4>

    <hr>

    <h4>B.Tech CSE</h4>

    <h4>Data Science & Artificial Intelligence</h4>

    <h4>Academic Project 2026</h4>

    </div>
    """, unsafe_allow_html=True)
# ============================================================
# ABOUT PAGE
# ============================================================

elif menu == "ℹ About":

    st.markdown("""
    <div class="hero">
        <h1>ℹ About This Project</h1>
        <p>
        AI-Powered Student Performance Prediction System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # =====================================================
    # PROJECT OVERVIEW
    # =====================================================

    st.header("🎓 Project Overview")

    st.markdown("""
This project uses **Machine Learning** to predict whether a student is likely
to **Pass** or **Fail** based on academic performance, attendance,
study habits, family background and behavioural factors.

The objective is to help teachers and students identify learning gaps
at an early stage and provide personalized recommendations for improvement.
""")

    st.divider()

    # =====================================================
    # PROJECT DETAILS
    # =====================================================

    c1, c2, c3 = st.columns(3)

    with c1:

        st.info("""
### 📚 Domain

Artificial Intelligence

Machine Learning

Data Science

Educational Analytics
""")

    with c2:

        st.success("""
### 🤖 Model

Random Forest

StandardScaler

Label Encoding

Scikit-Learn
""")

    with c3:

        st.warning("""
### 📊 Dataset

5000 Student Records

22 Features

Academic Dataset

Realistic Data
""")

    st.divider()

    # =====================================================
    # OBJECTIVES
    # =====================================================

    st.header("🎯 Project Objectives")

    objectives = [

        "Predict student academic performance",

        "Identify students at academic risk",

        "Improve educational decision making",

        "Visualize student performance",

        "Provide AI-based recommendations",

        "Support teachers and institutions"

    ]

    for obj in objectives:
        st.success("✅ " + obj)

    st.divider()

    # =====================================================
    # FEATURES
    # =====================================================

    st.header("🚀 Project Features")

    f1, f2 = st.columns(2)

    with f1:

        st.markdown("""
### 📊 Dashboard

- Interactive Charts

- KPI Cards

- Correlation Heatmap

- Student Analytics

- Download Dataset

- Data Filtering
""")

    with f2:

        st.markdown("""
### 🤖 Prediction

- Real-Time Prediction

- Confidence Score

- AI Recommendations

- Performance Score

- Prediction Report

- User Friendly Interface
""")

    st.divider()

    # =====================================================
    # SOFTWARE USED
    # =====================================================

    st.header("🛠 Software & Libraries")

    s1, s2, s3, s4 = st.columns(4)

    with s1:
        st.success("🐍 Python")

    with s2:
        st.success("📊 Streamlit")

    with s3:
        st.success("📈 Plotly")

    with s4:
        st.success("🤖 Scikit-Learn")

    st.divider()

    # =====================================================
    # GROUP MEMBERS
    # =====================================================

    st.header("👨‍💻 Group Members")

    members = pd.DataFrame({

        "Name":[

            "Shivam Chaurasia",

            "Siddhant Singh",

            "Shyamraj Singh"

        ],

        "Role":[

            "Team Leader",

            "Team Member",

            "Team Member"

        ]

    })

    st.dataframe(
        members,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # =====================================================
    # MODEL INFORMATION
    # =====================================================

    st.header("🧠 Machine Learning Pipeline")

    st.code("""

Student Dataset
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Label Encoding
        │
        ▼
Standard Scaling
        │
        ▼
Random Forest Model
        │
        ▼
Prediction
        │
        ▼
AI Recommendations

""")

    st.divider()

    # =====================================================
    # ACKNOWLEDGEMENT
    # =====================================================

    st.header("🙏 Acknowledgement")

    st.write("""

We sincerely thank our faculty members, mentors and institution
for providing continuous guidance and support during the development
of this project.

This application was developed as an academic project
to demonstrate the practical implementation of Artificial Intelligence,
Machine Learning and Data Visualization using Streamlit.

""")

    st.divider()

    # =====================================================
    # COPYRIGHT
    # =====================================================

    st.markdown("""
<div style="
background:linear-gradient(135deg,#1e3a8a,#7c3aed);
padding:30px;
border-radius:20px;
text-align:center;
color:white;
">

<h2>🎓 AI Student Performance Prediction System</h2>

<h3>Developed By</h3>

<h3>

👨‍💻 Shivam Chaurasia<br><br>

👨‍💻 Siddhant Singh<br><br>

👨‍💻 Shyamraj Singh

</h3>

<hr>

<h4>B.Tech Computer Science & Engineering</h4>

<h4>Data Science & Artificial Intelligence Project</h4>

<h4>© 2026 All Rights Reserved</h4>

</div>
""", unsafe_allow_html=True)


