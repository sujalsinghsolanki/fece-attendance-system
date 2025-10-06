# qr_attendance.py

from flask import Blueprint, request, render_template, jsonify, current_app, Response
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from config import Config
import qrcode
from io import BytesIO
import base64
from datetime import datetime, timedelta
import cv2
import numpy as np
import face_recognition
import time

qr_bp = Blueprint('qr', __name__)

@qr_bp.route('/api/generate_qr', methods=['POST'])
def generate_qr():
    try:
        data = request.get_json()
        csv_filename = data.get('csv_filename', '').strip()
        subject = data.get('subject', '').strip()
        faculty = data.get('faculty', '').strip()
        slot_id = data.get('slot_id', '').strip()

        # --- नई जाँच जोड़ी गई ---
        # यह सुनिश्चित करेगा कि खाली जानकारी वाला QR कोड न बने
        if not all([csv_filename, subject, faculty, slot_id]):
            print(f"[DEBUG] QR Generation Failed. Missing data: faculty='{faculty}', subject='{subject}', slot='{slot_id}'")
            return jsonify({'status': 'error', 'message': 'Missing or empty session details (Faculty, Subject, or Slot). Please start the session correctly.'}), 400

        expiration = datetime.utcnow() + timedelta(seconds=Config.QR_SUBMISSION_MAX_AGE)
        token_data = {
            'csv_filename': csv_filename,
            'subject': subject,
            'faculty': faculty,
            'slot_id': slot_id,
            'exp': expiration.timestamp()
        }
        
        ts = current_app.ts
        token = ts.dumps(token_data)
        
        qr_url = f"{request.host_url}qr_mark/{token}"
        qr = qrcode.QRCode(version=1, box_size=10, border=5)
        qr.add_data(qr_url)
        qr.make(fit=True)
        
        img = qr.make_image(fill_color="black", back_color="white")
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            'status': 'success',
            'image': f"data:image/png;base64,{img_str}",
            'expires_in_seconds': Config.QR_SUBMISSION_MAX_AGE
        })
        
    except Exception as e:
        print(f"[DEBUG] QR generation error: {e}")
        return jsonify({'status': 'error', 'message': 'Failed to generate QR code'}), 500

@qr_bp.route('/qr_mark/<token>')
def show_qr_attendance_page(token):
    try:
        ts = current_app.ts
        token_data = ts.loads(token, max_age=Config.QR_PAGE_LOAD_MAX_AGE)
        
        return render_template('qr_attendance_form.html',
                            faculty=token_data['faculty'],
                            subject=token_data['subject'],
                            slot=token_data['slot_id'],
                            token=token)
        
    except SignatureExpired:
        return render_template('qr_error.html', message="QR code has expired")
    except BadSignature:
        return render_template('qr_error.html', message="Invalid QR code")
    except Exception as e:
        print(f"[DEBUG] QR page error: {e}")
        return render_template('qr_error.html', message="An error occurred")

@qr_bp.route('/api/process_frame', methods=['POST'])
def process_frame():
    print("\n--- [DEBUG] Received a frame for processing ---")
    try:
        data = request.get_json()
        image_data = data.get('image_data')
        token = data.get('token')
        
        if not all([image_data, token]):
            print("[DEBUG] ERROR: Missing image_data or token.")
            return jsonify({'status': 'error', 'message': 'Missing parameters'}), 400
            
        ts = current_app.ts
        token_data = ts.loads(token, max_age=Config.QR_SUBMISSION_MAX_AGE)
        print(f"[DEBUG] Token successfully verified for subject: {token_data.get('subject')}")
        
        image_bytes = base64.b64decode(image_data.split(',')[1])
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            print("[DEBUG] ERROR: Frame could not be decoded.")
            return jsonify({'status': 'error', 'message': 'Invalid image data'}), 400
        print(f"[DEBUG] Image decoded successfully. Shape: {frame.shape}")
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        face_locations = face_recognition.face_locations(rgb_frame)
        print(f"[DEBUG] Found {len(face_locations)} face(s) in the frame.")
        
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        face_attendance = current_app.face_attendance
        recognized_names = []
        
        if not face_attendance.known_face_encodings:
             print("[DEBUG] WARNING: No known faces loaded in the system!")

        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(
                face_attendance.known_face_encodings, 
                face_encoding,
                tolerance=Config.FACE_RECOGNITION_TOLERANCE
            )
            
            name = "Unknown"
            if True in matches:
                first_match_index = matches.index(True)
                name = face_attendance.known_face_names[first_match_index]
                
            recognized_names.append(name)
            print(f"[DEBUG] Recognized name: {name}")
            
            if name != "Unknown":
                print(f"[DEBUG] Attempting to mark attendance for: {name}")
                face_attendance._mark_attendance(name)
            else:
                 print("[DEBUG] Name is 'Unknown', skipping attendance marking.")
        
        return jsonify({
            'status': 'success',
            'recognized_names': recognized_names,
            'face_count': len(face_locations)
        })
            
    except SignatureExpired:
        print("[DEBUG] ERROR: Token has expired.")
        return jsonify({'status': 'error', 'message': 'QR code has expired'}), 400
    except BadSignature:
        print("[DEBUG] ERROR: Invalid token signature.")
        return jsonify({'status': 'error', 'message': 'Invalid QR code'}), 400
    except Exception as e:
        print(f"[DEBUG] Frame processing error: {e}")
        return jsonify({'status': 'error', 'message': 'Processing failed'}), 500