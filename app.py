import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Student Dropout Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for beautiful styling ---
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-title {
        font-size: 1rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# --- Data Loading ---
@st.cache_data
def load_data():
    try:
        # Assumes the csv is in the same directory
        possible_files = list(Path(".").glob("student*.csv"))
        if not possible_files:
            return None
        df = pd.read_csv(possible_files[0])
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

df = load_data()

if df is None:
    st.error("No dataset found. Please ensure 'student dropout (1).csv' is present in the app directory.")
    st.stop()

# Determine standard column names dynamically based on the notebook
target_col = "Dropped_Out" if "Dropped_Out" in df.columns else None
age_col = "Age" if "Age" in df.columns else "age"
absence_col = next((c for c in ["Absences", "absences", "Number_of_Absences"] if c in df.columns), None)
grade_cols = [c for c in df.columns if c.lower() in ["g1", "g2", "g3", "final_grade", "grade_1", "grade_2"]]

# --- Sidebar ---
st.sidebar.image("https://img.icons8.com/clouds/200/000000/student-center.png", use_container_width=True)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard Overview", "Demographics & Background", "Academic Performance"])

# Shared variables
if target_col:
    dropout_rate = df[target_col].mean()
    total_students = len(df)
    total_dropouts = df[target_col].sum()
else:
    st.warning("Target column 'Dropped_Out' not found in dataset.")

# --- Page: Dashboard Overview ---
if page == "Dashboard Overview":
    st.title("🎓 Student Dropout Analysis Dashboard")
    st.markdown("Explore key factors influencing student retention and dropout rates using interactive visualization.")

    if target_col:
        # Metrics row
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Students</div>
                <div class="metric-value">{total_students:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Dropouts</div>
                <div class="metric-value" style="color: #e74c3c;">{total_dropouts:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Dropout Rate</div>
                <div class="metric-value" style="color: #f39c12;">{dropout_rate:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Target Distribution")
            # Create a donut chart using Plotly
            target_counts = df[target_col].value_counts().reset_index()
            target_counts.columns = ['Status', 'Count']
            target_counts['Status'] = target_counts['Status'].map({True: 'Dropped Out', False: 'Retained'})
            
            fig = px.pie(target_counts, values='Count', names='Status', hole=0.5, 
                         color='Status', color_discrete_map={'Dropped Out': '#e74c3c', 'Retained': '#2ecc71'})
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
            
        with col_chart2:
            st.subheader("Dropout Probability by Age")
            if age_col in df.columns:
                age_dropout = df.groupby(age_col)[target_col].mean().reset_index()
                fig2 = px.line(age_dropout, x=age_col, y=target_col, markers=True,
                               labels={age_col: 'Student Age', target_col: 'Probability of Dropout'})
                fig2.update_traces(line_color='#3498db', line_width=3, marker=dict(size=8))
                fig2.update_layout(margin=dict(t=20, b=0, l=0, r=0))
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Age column not found.")
                
        st.markdown("### Raw Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

# --- Page: Demographics & Background ---
elif page == "Demographics & Background":
    st.title("👥 Demographics & Socioeconomic Factors")
    
    st.markdown("Select an attribute to see how it affects dropout rates.")
    
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not cat_cols:
        cat_cols = [c for c in df.columns if df[c].nunique() < 10 and c != target_col]
        
    if cat_cols and target_col:
        selected_cat = st.selectbox("Select Demographic Feature", sorted(cat_cols))
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart of dropout rates by category
            rate = df.groupby(selected_cat)[target_col].mean().reset_index().sort_values(by=target_col, ascending=False)
            fig = px.bar(rate, x=selected_cat, y=target_col, text_auto='.1%',
                         color=target_col, color_continuous_scale='Reds',
                         labels={target_col: 'Dropout Rate'},
                         title=f"Dropout Rate by {selected_cat}")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            # Boxplot of Absences vs category (if absences exists)
            if absence_col:
                fig2 = px.box(df, x=selected_cat, y=absence_col, color=target_col,
                              labels={target_col: 'Dropped Out'},
                              title=f"Absences Distribution across {selected_cat}",
                              color_discrete_map={True: '#e74c3c', False: '#2ecc71'})
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("No Absence column found for analysis.")
    else:
        st.info("Not enough categorical features to analyze.")

# --- Page: Academic Performance ---
elif page == "Academic Performance":
    st.title("📚 Academic Performance")
    
    if target_col and grade_cols:
        st.markdown("Analyze how grades correlate with student dropouts.")
        
        selected_grade = st.selectbox("Select Grade Period", grade_cols)
        
        # Boxplot comparing grades between dropouts and non-dropouts
        fig = px.box(df, x=target_col, y=selected_grade, points="all",
                     color=target_col,
                     color_discrete_map={True: '#e74c3c', False: '#2ecc71'},
                     labels={target_col: 'Dropped Out', selected_grade: f'{selected_grade.capitalize()} Score'})
        
        # Format x-axis labels
        fig.update_xaxes(tickvals=[False, True], ticktext=["Retained", "Dropped Out"])
        st.plotly_chart(fig, use_container_width=True)
        
        # Histogram of Grades colored by dropout status
        st.subheader(f"Distribution of {selected_grade.capitalize()} Scores")
        fig_hist = px.histogram(df, x=selected_grade, color=target_col, 
                                barmode="overlay", marginal="box",
                                color_discrete_map={True: '#e74c3c', False: '#2ecc71'},
                                labels={target_col: 'Dropped Out'})
        st.plotly_chart(fig_hist, use_container_width=True)
        
    else:
        st.info("Grade columns or Target column missing from dataset.")

    if absence_col:
        st.subheader("Impact of Absences")
        df["high_absence"] = df[absence_col] > df[absence_col].median()
        
        absence_data = pd.crosstab(df["high_absence"], df[target_col], normalize="index").reset_index()
        absence_data = pd.melt(absence_data, id_vars=['high_absence'], value_vars=[False, True], 
                               var_name='Dropped Out', value_name='Proportion')
        
        absence_data['high_absence'] = absence_data['high_absence'].map({True: 'High Absences', False: 'Low Absences'})
        absence_data['Dropped Out'] = absence_data['Dropped Out'].map({True: 'Dropped Out', False: 'Retained'})
        
        fig_abs = px.bar(absence_data, x="high_absence", y="Proportion", color="Dropped Out",
                         color_discrete_map={'Dropped Out': '#e74c3c', 'Retained': '#2ecc71'},
                         title=f"Dropout Proportion by Absence Level (Median Split)",
                         text_auto='.1%')
        st.plotly_chart(fig_abs, use_container_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Data Profile:** {df.shape[0]} rows, {df.shape[1]} cols")
st.sidebar.caption("Built with Streamlit & Plotly")
