"""
VISO AI — Futuristic Web Dashboard
====================================
Professional Streamlit-based interface for Face Recognition & Attendance.
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os
import plotly.express as px
from datetime import datetime
import time

# Custom CSS for Neon Professional Look
def apply_neon_theme():
    st.markdown("""
        <style>
        .main {
            background-color: #0c0c0c;
            color: #e0e0e0;
        }
        .stButton>button {
            background-color: #00d7ff;
            color: black;
            border-radius: 5px;
            font-weight: bold;
            border: none;
            box-shadow: 0 0 10px #00d7ff;
        }
        .stMetric {
            background-color: #1a1a1a;
            border: 1px solid #00d7ff;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 0 15px rgba(0, 215, 255, 0.2);
        }
        header {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)

# Main Application
def main():
    st.set_page_config(page_title="VISO AI Dashboard", page_icon="🧠", layout="wide")
    apply_neon_theme()
    
    st.sidebar.title("🧠 VISO AI")
    st.sidebar.markdown("---")
    menu = st.sidebar.selectbox("Navigation", ["Dashboard", "Real-time Monitoring", "Database Management", "Liveness Reports"])
    
    if menu == "Dashboard":
        render_dashboard()
    elif menu == "Real-time Monitoring":
        render_webcam()
    elif menu == "Database Management":
        render_database()
    elif menu == "Liveness Reports":
        render_reports()

def render_dashboard():
    st.title("📊 Attendance Analytics")
    
    # Load today's attendance
    today = datetime.now().strftime('%Y-%m-%d')
    file_path = f"data/attendance/attendance_{today}.csv"
    
    col1, col2, col3 = st.columns(3)
    
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        total_present = df['Name'].nunique()
        latest_entry = df.iloc[-1]['Name'] if not df.empty else "None"
        
        col1.metric("Today's Attendance", total_present, delta="Live")
        col2.metric("Latest Recognition", latest_entry)
        col3.metric("System Status", "Secure", delta_color="normal")
        
        st.markdown("---")
        
        # Charts
        if not df.empty:
            st.subheader("Time-based Activity")
            # Combine Date and Time for accurate resampling
            df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
            df_hour = df.resample('h', on='Datetime').count().rename(columns={'Name': 'Count'}).reset_index()
            fig = px.line(df_hour, x='Datetime', y='Count', title="Attendance Flow", markers=True, color_discrete_sequence=['#00d7ff'])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e0e0")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No attendance records today yet.")
        
    else:
        col1.metric("Today's Attendance", 0)
        col2.metric("Latest Recognition", "None")
        col3.metric("System Status", "Idle")
        st.info("Waiting for data... Start monitoring to record attendance!")

def render_webcam():
    st.title("🛡️ Real-time Security Cloud")
    st.warning("Webcam integration in browser requires a secure context (HTTPS) or local development.")
    
    # Placeholder for Video Stream
    st.markdown("### Live Feed Placeholder")
    st.image("https://via.placeholder.com/640x480.png?text=AI+Monitoring+Active+Wait+for+Backend", use_container_width=True)
    
    st.write("Current Session History:")
    st.table(pd.DataFrame(columns=["Name", "Status", "Time", "Liveness"]))

def render_database():
    st.title("🗄️ Face Database Management")
    from src.database import FaceDatabase
    db = FaceDatabase()
    persons = db.list_persons()
    
    if persons:
        df_users = pd.DataFrame({"Name": persons})
        st.dataframe(df_users, use_container_width=True)
        
        selected_user = st.selectbox("Select User to manage", persons)
        if st.button(f"Delete Records for {selected_user}"):
            st.error(f"Deleting data for {selected_user}...")
            # Logic here
    else:
        st.write("No users registered.")

def render_reports():
    st.title("📑 Attendance Logs")
    log_dir = 'data/attendance'
    files = sorted(os.listdir(log_dir)) if os.path.exists(log_dir) else []
    
    if files:
        selected_file = st.selectbox("Select Attendance Date", files)
        df = pd.read_csv(os.path.join(log_dir, selected_file))
        st.dataframe(df, use_container_width=True)
        
        st.download_button(
            label="Download as CSV",
            data=df.to_csv(index=False).encode('utf-8'),
            file_name=selected_file,
            mime='text/csv',
        )
    else:
        st.write("No reports available.")

if __name__ == "__main__":
    main()
