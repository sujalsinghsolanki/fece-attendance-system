import os
import sqlite3
import csv
from flask import Blueprint, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import face_recognition
import pickle
from utils import login_required

student_bp = Blueprint('student', __name__, url_prefix='/students')

def get_db_connection():
    conn = sqlite3.connect('attendance.db')
    conn.row_factory = sqlite3.Row
    return conn

@student_bp.route('/')
@login_required
def students_page():
    return render_template('students.html')

@student_bp.route('/api/student_list')
@login_required
def api_student_list():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM students ORDER BY name')
        students = cursor.fetchall()
        conn.close()
        
        student_list = []
        for student in students:
            student_dict = dict(student)
            if student_dict.get('photo_path'):
                student_dict['photo_url'] = '/' + student_dict['photo_path']
            else:
                student_dict['photo_url'] = '/static/default_avatar.png'
            student_list.append(student_dict)
        
        return jsonify({'status': 'success', 'students': student_list})
    except Exception as e:
        print(f"[ERROR] Student list: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@student_bp.route('/api/add_student', methods=['POST'])
@login_required
def api_add_student():
    try:
        name = request.form.get('name', '').strip()
        roll_number = request.form.get('roll_number', '').strip()
        email = request.form.get('email', '').strip()
        photo = request.files.get('photo')
        
        if not name or not roll_number:
            return jsonify({'status': 'error', 'message': 'Name and roll number are required'}), 400
        
        photo_path = None
        if photo and photo.filename:
            filename = secure_filename(f"{roll_number}_{photo.filename}")
            photo_dir = os.path.join('static', 'student_photos')
            os.makedirs(photo_dir, exist_ok=True)
            photo_path = os.path.join(photo_dir, filename)
            photo.save(photo_path)
            
            dataset_dir = os.path.join('dataset', name)
            os.makedirs(dataset_dir, exist_ok=True)
            dataset_photo_path = os.path.join(dataset_dir, filename)
            photo.seek(0)
            photo.save(dataset_photo_path)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO students (name, roll_number, email, photo_path) VALUES (?, ?, ?, ?)',
            (name, roll_number, email or None, photo_path)
        )
        conn.commit()
        conn.close()
        
        update_face_encodings()
        
        return jsonify({'status': 'success', 'message': 'Student added successfully'})
    
    except sqlite3.IntegrityError:
        return jsonify({'status': 'error', 'message': 'Roll number already exists'}), 400
    except Exception as e:
        print(f"[ERROR] Add student: {e}")
        return jsonify({'status': 'error', 'message': f'Failed to add student: {str(e)}'}), 500

@student_bp.route('/api/delete_student/<int:student_id>', methods=['DELETE'])
@login_required
def api_delete_student(student_id):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT photo_path, name FROM students WHERE id = ?', (student_id,))
        student = cursor.fetchone()
        
        if student:
            if student['photo_path'] and os.path.exists(student['photo_path']):
                os.remove(student['photo_path'])
            
            dataset_dir = os.path.join('dataset', student['name'])
            if os.path.exists(dataset_dir):
                import shutil
                shutil.rmtree(dataset_dir)
        
        cursor.execute('DELETE FROM students WHERE id = ?', (student_id,))
        conn.commit()
        conn.close()
        
        update_face_encodings()
        
        return jsonify({'status': 'success', 'message': 'Student deleted'})
    except Exception as e:
        print(f"[ERROR] Delete student: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@student_bp.route('/api/bulk_upload', methods=['POST'])
@login_required
def api_bulk_upload():
    try:
        csv_file = request.files.get('csv_file')
        if not csv_file:
            return jsonify({'status': 'error', 'message': 'No CSV file uploaded'}), 400
        
        csv_content = csv_file.read().decode('utf-8').splitlines()
        reader = csv.DictReader(csv_content)
        
        success_count = 0
        error_count = 0
        errors = []
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        for row in reader:
            try:
                name = row.get('name', '').strip()
                roll_number = row.get('roll_number', '').strip()
                email = row.get('email', '').strip()
                
                if name and roll_number:
                    cursor.execute(
                        'INSERT INTO students (name, roll_number, email) VALUES (?, ?, ?)',
                        (name, roll_number, email or None)
                    )
                    success_count += 1
                else:
                    error_count += 1
                    errors.append(f"Missing data in row: {row}")
            except sqlite3.IntegrityError:
                error_count += 1
                errors.append(f"Duplicate roll number: {roll_number}")
            except Exception as e:
                error_count += 1
                errors.append(f"Error processing {roll_number}: {str(e)}")
        
        conn.commit()
        conn.close()
        
        return jsonify({
            'status': 'success',
            'success_count': success_count,
            'error_count': error_count,
            'errors': errors
        })
    
    except Exception as e:
        print(f"[ERROR] Bulk upload: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

def update_face_encodings():
    try:
        dataset_dir = 'dataset'
        if not os.path.exists(dataset_dir):
            print("[ENCODING] Dataset directory not found")
            return
        
        known_encodings = []
        known_names = []
        
        for person_name in os.listdir(dataset_dir):
            person_dir = os.path.join(dataset_dir, person_name)
            if not os.path.isdir(person_dir):
                continue
            
            for filename in os.listdir(person_dir):
                if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                image_path = os.path.join(person_dir, filename)
                try:
                    image = face_recognition.load_image_file(image_path)
                    encodings = face_recognition.face_encodings(image, model='hog')
                    
                    if encodings:
                        known_encodings.append(encodings[0])
                        known_names.append(person_name)
                        print(f"[ENCODING] Encoded {filename} for {person_name}")
                except Exception as e:
                    print(f"[ENCODING ERROR] {filename}: {e}")
        
        if known_encodings:
            with open("encodings.pickle", "wb") as f:
                pickle.dump({"encodings": known_encodings, "names": known_names}, f)
            print(f"[ENCODING] Saved {len(known_encodings)} face encodings")
        else:
            print("[ENCODING] No faces found to encode")
    
    except Exception as e:
        print(f"[ENCODING ERROR] {e}")