# records_routes.py

import os
import csv
import glob
from datetime import datetime
from flask import Blueprint, render_template, jsonify, request, send_file
import pandas as pd

records_bp = Blueprint('records', __name__)

@records_bp.route('/records')
def view_records():
    return render_template('records.html')

@records_bp.route('/api/attendance_records')
def get_attendance_records():
    try:
        # Get all CSV files
        csv_files = glob.glob("attendance_*.csv") + glob.glob("attendance_records/attendance_*.csv")
        
        all_records = []
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                df['File'] = os.path.basename(file_path)
                df['Date'] = pd.to_datetime(df['File'].str.extract(r'(\d{4}-\d{2}-\d{2})')[0])
                all_records.append(df)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue
        
        if not all_records:
            return jsonify({'records': [], 'total_files': 0})
        
        # Combine all records
        combined_df = pd.concat(all_records, ignore_index=True)
        
        # Apply filters
        faculty_filter = request.args.get('faculty')
        subject_filter = request.args.get('subject')
        date_filter = request.args.get('date')
        
        if faculty_filter:
            combined_df = combined_df[combined_df['Faculty'].str.contains(faculty_filter, case=False, na=False)]
        if subject_filter:
            combined_df = combined_df[combined_df['Subject'].str.contains(subject_filter, case=False, na=False)]
        if date_filter:
            combined_df = combined_df[combined_df['Date'] == date_filter]
        
        # Convert to records
        records = combined_df.to_dict('records')
        
        return jsonify({
            'records': records,
            'total_files': len(csv_files),
            'total_records': len(records)
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@records_bp.route('/api/download_records')
def download_records():
    try:
        # Get filter parameters
        faculty = request.args.get('faculty', '')
        subject = request.args.get('subject', '')
        date = request.args.get('date', '')
        
        # Create filtered CSV
        csv_files = glob.glob("attendance_*.csv") + glob.glob("attendance_records/attendance_*.csv")
        
        all_records = []
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                df['File'] = os.path.basename(file_path)
                df['Date'] = pd.to_datetime(df['File'].str.extract(r'(\d{4}-\d{2}-\d{2})')[0])
                all_records.append(df)
            except:
                continue
        
        if not all_records:
            return jsonify({'status': 'error', 'message': 'No records found'}), 404
        
        combined_df = pd.concat(all_records, ignore_index=True)
        
        # Apply filters
        if faculty:
            combined_df = combined_df[combined_df['Faculty'].str.contains(faculty, case=False, na=False)]
        if subject:
            combined_df = combined_df[combined_df['Subject'].str.contains(subject, case=False, na=False)]
        if date:
            combined_df = combined_df[combined_df['Date'] == date]
        
        # Save to temporary file
        output_path = f"filtered_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        combined_df.to_csv(output_path, index=False)
        
        return send_file(output_path, as_attachment=True, download_name=output_path)
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500