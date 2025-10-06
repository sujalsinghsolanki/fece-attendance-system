
# qr_routes.py
import os
import csv
import math
from flask import Blueprint, request, render_template, jsonify, current_app
from itsdangerous import BadSignature, SignatureExpired
from config import Config
import qrcode
from io import BytesIO
import base64
from datetime import datetime, timedelta
import cv2
import numpy as np
import face_recognition

qr_bp = Blueprint('qr', __name__)

# -----------------------------------------
# Helper: Haversine formula for distance
# -----------------------------------------
def calculate_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two lat/lon points in meters (Haversine)."""
    R = 6371000  # Earth radius in meters
    lat1_rad = math.radians(float(lat1))
    lon1_rad = math.radians(float(lon1))
    lat2_rad = math.radians(float(lat2))
    lon2_rad = math.radians(float(lon2))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# -----------------------------------------
# /api/generate_qr
# Accepts either `faculty_lat`/`faculty_lon` OR `latitude`/`longitude`
# Returns: { status: 'success', image: 'data:image/png;base64,...', expires_in_seconds: INT }
# -----------------------------------------
@qr_bp.route('/api/generate_qr', methods=['POST'])
def generate_qr():
    try:
        data = request.get_json(force=True) or {}

        # accept both naming schemes from different client versions
        faculty_lat = data.get('faculty_lat', data.get('latitude'))
        faculty_lon = data.get('faculty_lon', data.get('longitude'))

        # if browser didn't send location, we will still allow generation but token will miss location
        # (you can alter this policy to require location)
        try:
            faculty_lat = float(faculty_lat) if faculty_lat is not None else None
            faculty_lon = float(faculty_lon) if faculty_lon is not None else None
        except (TypeError, ValueError):
            faculty_lat = None
            faculty_lon = None

        csv_filename = (data.get('csv_filename') or '').strip()
        subject = (data.get('subject') or '').strip()
        faculty = (data.get('faculty') or '').strip()
        slot_id = (data.get('slot_id') or '').strip()

        if not all([csv_filename, subject, faculty, slot_id]):
            return jsonify({'status': 'error', 'message': 'Missing session details (csv/subject/faculty/slot).'}), 400

        expiration = datetime.utcnow() + timedelta(seconds=Config.QR_SUBMISSION_MAX_AGE)
        token_data = {
            'csv_filename': csv_filename,
            'subject': subject,
            'faculty': faculty,
            'slot_id': slot_id,
            # Include location only if provided
            'faculty_lat': faculty_lat,
            'faculty_lon': faculty_lon,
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
        img_b64 = base64.b64encode(buffered.getvalue()).decode('ascii')
        data_uri = f"data:image/png;base64,{img_b64}"

        # Return both field names some clients expect
        return jsonify({
            'status': 'success',
            'image': data_uri,
            'qr': data_uri,
            'expires_in_seconds': Config.QR_SUBMISSION_MAX_AGE
        })

    except Exception as e:
        print(f"[DEBUG] generate_qr error: {e}")
        return jsonify({'status': 'error', 'message': 'Failed to generate QR code'}), 500


# -----------------------------------------
# GET /qr_mark/<token> - page shown to student scanning the QR
# -----------------------------------------
@qr_bp.route('/qr_mark/<token>')
def show_qr_attendance_page(token):
    try:
        ts = current_app.ts
        token_data = ts.loads(token, max_age=Config.QR_PAGE_LOAD_MAX_AGE)

        # session check
        face_attendance = current_app.face_attendance
        if not face_attendance.session_active or face_attendance.csv_filename != token_data.get('csv_filename'):
            return render_template('qr_error.html', message="This attendance session is no longer active.")

        return render_template('qr_attendance_form.html',
                               faculty=token_data.get('faculty', ''),
                               subject=token_data.get('subject', ''),
                               slot=token_data.get('slot_id', ''),
                               token=token)

    except SignatureExpired:
        return render_template('qr_error.html', message="QR code has expired")
    except BadSignature:
        return render_template('qr_error.html', message="Invalid QR code")
    except Exception as e:
        print(f"[DEBUG] qr_mark error: {e}")
        return render_template('qr_error.html', message="An error occurred")


# -----------------------------------------
# POST /api/process_frame
# Expected payload: { image_data: <dataURI>, token: <token>, latitude: <float>, longitude: <float> }
# -----------------------------------------
@qr_bp.route('/api/process_frame', methods=['POST'])
def process_frame():
    try:
        data = request.get_json(force=True) or {}
        image_data = data.get('image_data')
        token = data.get('token')

        # Accept either (latitude, longitude) or (student_lat, student_lon)
        student_lat = data.get('latitude', data.get('student_lat'))
        student_lon = data.get('longitude', data.get('student_lon'))

        if not image_data or not token:
            return jsonify({'status': 'error', 'message': 'Missing image data or token.'}), 400

        ts = current_app.ts
        token_data = ts.loads(token, max_age=Config.QR_SUBMISSION_MAX_AGE)

        # Optional: get faculty location that was stored in token
        faculty_lat = token_data.get('faculty_lat')
        faculty_lon = token_data.get('faculty_lon')

        # If both faculty location and student location exist -> enforce distance check
        if faculty_lat is not None and faculty_lon is not None and student_lat is not None and student_lon is not None:
            try:
                faculty_lat_f = float(faculty_lat)
                faculty_lon_f = float(faculty_lon)
                student_lat_f = float(student_lat)
                student_lon_f = float(student_lon)
            except (TypeError, ValueError):
                return jsonify({'status': 'error', 'message': 'Invalid geolocation format.'}), 400

            distance_m = calculate_distance(faculty_lat_f, faculty_lon_f, student_lat_f, student_lon_f)
            print(f"[DEBUG] geolocation distance: {distance_m:.2f} m")

            if distance_m > getattr(Config, 'QR_GEOLOCATION_RADIUS_METERS', 150):
                return jsonify({
                    'status': 'location_error',
                    'message': f'You are {int(distance_m)}m away. Must be within {getattr(Config, "QR_GEOLOCATION_RADIUS_METERS", 150)}m.'
                }), 403

        # Session validation
        face_attendance = current_app.face_attendance
        if not face_attendance.session_active or face_attendance.csv_filename != token_data.get('csv_filename'):
            return jsonify({'status': 'error', 'message': 'This attendance session has ended.'}), 400

        # Decode image_data (accept both data URI or raw base64)
        try:
            if ',' in image_data:
                b64data = image_data.split(',', 1)[1]
            else:
                b64data = image_data
            image_bytes = base64.b64decode(b64data)
        except Exception:
            return jsonify({'status': 'error', 'message': 'Invalid image data (base64).'}), 400

        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'status': 'error', 'message': 'Could not decode image.'}), 400

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        if not face_locations:
            return jsonify({'status': 'no_face', 'message': 'No face found. Please get closer.'})

        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(
                face_attendance.known_face_encodings,
                face_encoding,
                tolerance=getattr(Config, 'FACE_RECOGNITION_TOLERANCE', 0.6)
            )

            name = "Unknown"
            if True in matches:
                first_match_index = matches.index(True)
                name = face_attendance.known_face_names[first_match_index]

            if name != "Unknown":
                # mark attendance (assumes _mark_attendance exists)
                face_attendance._mark_attendance(name)
                return jsonify({'status': 'recognized', 'message': f'Attendance marked for {name}!'})

        return jsonify({'status': 'unknown_face', 'message': 'Face detected, but not recognized.'})

    except SignatureExpired:
        return jsonify({'status': 'error', 'message': 'QR code session has expired.'}), 400
    except BadSignature:
        return jsonify({'status': 'error', 'message': 'Invalid QR code signature.'}), 400
    except Exception as e:
        print(f"[DEBUG] process_frame error: {e}")
        return jsonify({'status': 'error', 'message': 'Unexpected server error.'}), 500


# -----------------------------------------
# /api/qr_session_status
# -----------------------------------------
@qr_bp.route('/api/qr_session_status', methods=['POST'])
def qr_session_status():
    try:
        data = request.get_json(force=True) or {}
        token = data.get('token')
        if not token:
            return jsonify({'status': 'error', 'message': 'Missing token'}), 400

        ts = current_app.ts
        token_data = ts.loads(token, max_age=Config.QR_PAGE_LOAD_MAX_AGE)

        face_attendance = current_app.face_attendance
        if not face_attendance.session_active or face_attendance.csv_filename != token_data.get('csv_filename'):
            return jsonify({'status': 'error', 'message': 'Session has ended.'}), 400

        csv_filename = token_data.get('csv_filename')
        attendees = []
        if csv_filename and os.path.exists(csv_filename):
            with open(csv_filename, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    attendees.append(row.get('Student Name', '') or row.get('name', ''))

        return jsonify({'status': 'success', 'attendees': attendees})

    except (SignatureExpired, BadSignature):
        return jsonify({'status': 'error', 'message': 'Invalid or expired session token'}), 400
    except Exception as e:
        print(f"[DEBUG] qr_session_status error: {e}")
        return jsonify({'status': 'error', 'message': 'Could not retrieve session status'}), 500