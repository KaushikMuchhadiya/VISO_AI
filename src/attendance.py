"""
VISO AI — Attendance Management Module
========================================
Handles recording and exporting attendance data.
"""

import os
import pandas as pd
from datetime import datetime

class AttendanceManager:
    def __init__(self, attendance_dir='data/attendance'):
        self.attendance_dir = attendance_dir
        os.makedirs(self.attendance_dir, exist_ok=True)
        self.daily_file = os.path.join(self.attendance_dir, f"attendance_{datetime.now().strftime('%Y-%m-%d')}.csv")
        
        # Load or create today's attendance file
        if os.path.exists(self.daily_file):
            self.df = pd.read_csv(self.daily_file)
        else:
            self.df = pd.DataFrame(columns=['Name', 'Time', 'Date', 'Status'])
            self.df.to_csv(self.daily_file, index=False)
            
        # Keep track of who has been marked present in the current session
        self.marked_names = set(self.df['Name'].tolist())

    def mark_attendance(self, name):
        """Record attendance for a person if not already marked today."""
        if name == "Unknown" or name in self.marked_names:
            return False
            
        now = datetime.now()
        new_entry = {
            'Name': name,
            'Time': now.strftime('%H:%M:%S'),
            'Date': now.strftime('%Y-%m-%d'),
            'Status': 'Present'
        }
        
        # Add to dataframe and save
        self.df = pd.concat([self.df, pd.DataFrame([new_entry])], ignore_index=True)
        self.df.to_csv(self.daily_file, index=False)
        self.marked_names.add(name)
        
        print(f"[✓] Attendance marked for: {name} @ {new_entry['Time']}")
        return True

    def get_todays_stats(self):
        """Return basic stats for today's attendance."""
        return {
            'total_present': len(self.marked_names),
            'names': list(self.marked_names)
        }

    def export_to_excel(self):
        """Export today's attendance to Excel format."""
        excel_file = self.daily_file.replace('.csv', '.xlsx')
        self.df.to_excel(excel_file, index=False)
        return excel_file
