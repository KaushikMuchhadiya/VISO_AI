"""
VISO AI — Attendance Report Generator
======================================
Generates a clean, professional summary of today's attendance.
"""

import os
import pandas as pd
from datetime import datetime

def generate_report():
    today = datetime.now().strftime('%Y-%m-%d')
    file_path = os.path.join('data', 'attendance', f"attendance_{today}.csv")
    
    print("\n" + "="*50)
    print(f"       🧠 VISO AI - DAILY ATTENDANCE REPORT")
    print(f"               Date: {today}")
    print("="*50)
    
    if not os.path.exists(file_path):
        print(f"\n[!] No attendance records found for today ({today}).")
        print("    Please run the webcam and mark some attendance first!")
    else:
        df = pd.read_csv(file_path)
        if df.empty:
             print("\n[!] Attendance log is empty.")
        else:
            # Print Summary
            print(f"\n📊 SUMMARY:")
            print(f"   Total Present: {len(df)}")
            print(f"   Unique Persons: {df['Name'].nunique()}")
            
            print(f"\n📑 DETAILED LOG:")
            print("-" * 45)
            # Formatting for display
            print(f"{'NAME':<15} | {'TIME':<10} | {'STATUS':<10}")
            print("-" * 45)
            for _, row in df.iterrows():
                print(f"{row['Name']:<15} | {row['Time']:<10} | {row['Status']:<10}")
            print("-" * 45)
            
    print("="*50 + "\n")

if __name__ == "__main__":
    generate_report()
