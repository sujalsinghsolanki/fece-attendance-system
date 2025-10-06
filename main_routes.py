import os
import csv
import cv2
import numpy as np
import time
from datetime import datetime, date, time as dtime
from flask import (Blueprint, Response, jsonify, request, send_from_directory, 
                   session, redirect, url_for, render_template, current_app)
import face_recognition
from config import Config
from attendance_core import find_current_slot
from video_stream import VideoStreamWidget

main_bp = Blueprint('main', __name__)

def get_face_attendance():
    """Access face_attendance instance from app context."""
    return current_app.face_attendance

def login_required(f):
    """Decorator to check if a user is logged in."""
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

def generate_frames(face_attendance_instance):
    """Enhanced generator without emojis"""
    last_known_locations, last_known_names = [], []
    frame_counter = 0
    
    while True:
        try:
            if not face_attendance_instance.session_active or face_attendance_instance.camera_widget is None:
                # Instruction frame without emojis
                blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank_frame, "Camera Off - Start Session", (80, 200), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(blank_frame, "SINGLE BLINK MODE", (100, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(blank_frame, "Blink once naturally for attendance", (70, 280), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                ret, buffer = cv2.imencode('.jpg', blank_frame)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.1)
                continue

            success, frame = face_attendance_instance.camera_widget.read()
            if not success or frame is None:
                time.sleep(0.05)
                continue

            # Face recognition every few frames
            frame_counter += 1
            if frame_counter % 3 == 0:
                small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                last_known_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
                encodings = face_recognition.face_encodings(rgb_small_frame, last_known_locations)
                last_known_names = []

                for enc in encodings:
                    matches = face_recognition.compare_faces(
                        face_attendance_instance.known_face_encodings, enc, 
                        tolerance=0.5
                    )
                    name = "Unknown"
                    
                    if True in matches:
                        first_match_index = matches.index(True)
                        name = face_attendance_instance.known_face_names[first_match_index]
                    
                    last_known_names.append(name)

            # Process each detected face for blink attendance
            if last_known_names and len(last_known_names) > 0:
                primary_person = last_known_names[0]
                if primary_person != "Unknown":
                    attendance_success, status_msg, frame = \
                        face_attendance_instance.process_person_for_blink_attendance(primary_person, frame)

            # Draw face boxes and instructions
            scale_up = 2.0
            for (top, right, bottom, left), name in zip(last_known_locations, last_known_names):
                top, right, bottom, left = int(top * scale_up), int(right * scale_up), int(bottom * scale_up), int(left * scale_up)
                
                # Color coding without emojis
                if name in face_attendance_instance.marked_attendance:
                    color = (0, 255, 0)
                    label = f"{name} DONE"
                elif name in face_attendance_instance.person_blink_status:
                    status = face_attendance_instance.person_blink_status[name]
                    if status['liveness_confirmed']:
                        color = (0, 255, 0)
                        label = f"{name} DONE"
                    else:
                        color = (255, 165, 0)
                        label = f"{name} Blink:{status['blink_count']}/1"
                else:
                    color = (0, 0, 255)
                    label = name
                
                # Draw rectangle and label
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                cv2.putText(frame, label, (left + 6, bottom - 6), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

            # Header instructions without emojis
            cv2.putText(frame, "SINGLE BLINK MODE", (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, "Blink once naturally for attendance", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        except Exception as e:
            print(f"Frame generation error: {e}")
            time.sleep(0.1)
@main_bp.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@main_bp.route('/attendance')
@login_required
def attendance():
    return render_template('attendance.html')

# --- API Routes ---
@main_bp.route('/api/cameras')
@login_required
def list_cameras():
    """Detects and lists available camera sources."""
    try:
        cameras = []
        for index in range(5):
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                cameras.append(index)
            cap.release()
        print(f"Detected cameras: {cameras}")
        return jsonify({"cameras": cameras if cameras else [0]})
    except Exception as e:
        print(f"Camera list error: {e}")
        return jsonify({"cameras": [0], "message": "Error detecting cameras, defaulting to Camera 0."})

@main_bp.route('/api/slots')
@login_required
def list_slots():
    """Lists available lecture slots and identifies the current one."""
    try:
        now = datetime.now()
        current = find_current_slot(now)
        resp = [
            {
                "id": s_config["id"],
                "start": dtime(*s_config["start"]).strftime("%H:%M"),
                "end": dtime(*s_config["end"]).strftime("%H:%M"),
                "isCurrent": current is not None and s_config["id"] == current["id"]
            }
            for s_config in Config.LECTURE_SLOTS
        ]
        print(f"Current slots: {resp}, auto-selected: {current['id'] if current else 'None'}")
        return jsonify({
            "slots": resp,
            "autoSelected": current["id"] if current else None,
            "serverNow": now.strftime("%H:%M")
        })
    except Exception as e:
        print(f"Slots error: {e}")
        return jsonify({"slots": [], "autoSelected": None, "serverNow": datetime.now().strftime("%H:%M"), "message": "Error loading lecture slots."})

@main_bp.route('/video_feed')
@login_required
def video_feed():
    """Provides a video stream for the frontend."""
    face_attendance_instance = get_face_attendance()
    return Response(generate_frames(face_attendance_instance), mimetype='multipart/x-mixed-replace; boundary=frame')

@main_bp.route('/api/start_session', methods=['POST'])
@login_required
def start_session():
    try:
        data = request.get_json()
        face_attendance_instance = get_face_attendance()
        success = face_attendance_instance.start_new_session(
            faculty=data.get('faculty'),
            subject=data.get('subject'),
            camera_source=data.get('camera_source', 0),
            slot_id=data.get('slot_id'),
            manual_start_time=data.get('manual_start_time')
        )
        if success:
            return jsonify({
                "status": "success", 
                "message": "Session started successfully.",
                "slot_id": face_attendance_instance.current_slot_id,
                "expected_start": face_attendance_instance.expected_start_dt.strftime("%H:%M") if face_attendance_instance.expected_start_dt else None,
                "csv": face_attendance_instance.csv_filename
            })
        else:
            return jsonify({"status": "error", "message": "Failed to start camera. Please check if it is in use."}), 500
    except Exception as e:
        print(f"Start session API error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@main_bp.route('/api/stop_session', methods=['POST'])
@login_required
def stop_session():
    try:
        face_attendance_instance = get_face_attendance()
        final_list, filename = face_attendance_instance.stop_current_session()
        return jsonify({
            "status": "success", 
            "message": "Session stopped.", 
            "final_attendance": final_list, 
            "filename": filename
        })
    except Exception as e:
        print(f"Stop session API error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@main_bp.route('/api/pause_camera', methods=['POST'])
@login_required
def pause_camera():
    """Temporarily pause camera without stopping session"""
    try:
        face_attendance_instance = get_face_attendance()
        if (face_attendance_instance.session_active and 
            face_attendance_instance.camera_widget):
            
            # Release camera but keep session active
            face_attendance_instance.camera_widget.release()
            face_attendance_instance.camera_widget = None
            print("Camera paused temporarily for QR generation")
            return jsonify({'status': 'success', 'message': 'Camera paused'})
        return jsonify({'status': 'success', 'message': 'No active camera to pause'})
    except Exception as e:
        print(f"Camera pause error: {e}")
        return jsonify({'status': 'error', 'message': 'Failed to pause camera'}), 500

@main_bp.route('/api/resume_camera', methods=['POST'])
@login_required
def resume_camera():
    """Resume camera after QR is closed"""
    try:
        face_attendance_instance = get_face_attendance()
        
        # Check if session is still active but camera is not running
        if (face_attendance_instance.session_active and 
            not face_attendance_instance.camera_widget):
            
            data = request.get_json() or {}
            camera_source = data.get('camera_source', 0)
            
            print(f"Attempting to resume camera with source: {camera_source}")
            
            # Reinitialize camera
            face_attendance_instance.camera_widget = VideoStreamWidget(src=camera_source)
            
            # Check if camera started successfully
            if (face_attendance_instance.camera_widget and 
                face_attendance_instance.camera_widget.thread is not None):
                print("Camera resumed successfully")
                return jsonify({'status': 'success', 'message': 'Camera resumed'})
            else:
                print("Failed to restart camera thread")
                return jsonify({'status': 'error', 'message': 'Failed to restart camera'}), 500
        
        return jsonify({'status': 'success', 'message': 'Camera already running or session inactive'})
    except Exception as e:
        print(f"Camera resume error: {e}")
        return jsonify({'status': 'error', 'message': f'Failed to resume camera: {str(e)}'}), 500
@main_bp.route('/api/check_session_status')
@login_required
def check_session_status():
    """Check current session status"""
    try:
        face_attendance_instance = get_face_attendance()
        return jsonify({
            'status': 'success',
            'session_active': face_attendance_instance.session_active,
            'camera_active': face_attendance_instance.camera_widget is not None,
            'csv_filename': face_attendance_instance.csv_filename,
            'current_slot': face_attendance_instance.current_slot_id,
            'marked_count': len(face_attendance_instance.marked_attendance)
        })
    except Exception as e:
        print(f"Session status check error: {e}")
        return jsonify({'status': 'error', 'message': 'Failed to check session status'}), 500

@main_bp.route('/api/attendance_detailed')
@login_required
def api_attendance_detailed():
    try:
        face_attendance_instance = get_face_attendance()
        items = []
        if face_attendance_instance.session_active and os.path.exists(face_attendance_instance.csv_filename):
            with open(face_attendance_instance.csv_filename, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    items.append(row)
        return jsonify(items)
    except Exception as e:
        print(f"Attendance detailed API error: {e}")
        return jsonify([])

@main_bp.route('/api/download/<path:filename>')
@login_required
def download_file(filename):
    try:
        return send_from_directory(os.getcwd(), filename, as_attachment=True)
    except FileNotFoundError:
        return jsonify({"status": "error", "message": "File not found."}), 404
    except Exception as e:
        print(f"Download error: {e}")
        return jsonify({"status": "error", "message": "Download failed."}), 500

@main_bp.route('/api/stop_video_feed', methods=['POST'])
@login_required
def stop_video_feed():
    """A dedicated route to stop only the camera feed."""
    try:
        face_attendance = current_app.face_attendance
        if face_attendance and hasattr(face_attendance, 'camera_widget') and face_attendance.camera_widget:
            face_attendance.camera_widget.release()
            face_attendance.camera_widget = None
            print("Dashboard video feed stopped via API call.")
            return jsonify({'status': 'success', 'message': 'Video feed stopped.'})
        else:
            return jsonify({'status': 'warning', 'message': 'No active video feed to stop.'})
    except Exception as e:
        print(f"Error stopping video feed: {e}")
        return jsonify({'status': 'error', 'message': 'Could not stop video feed.'}), 500
@main_bp.route('/test_students')
@login_required
def test_students_redirect():
    """Test students page redirect"""
    print("🔗 Testing students redirect...")
    return redirect('/students')
@main_bp.route('/api/student_list')
@login_required
def api_student_list():
    """Get list of all students for dashboard"""
    try:
        # This is a placeholder - you'll need to implement based on your student database
        # For now, return dummy data
        return jsonify({
            'status': 'success',
            'students': [
                {'id': 1, 'name': 'Student 1'},
                {'id': 2, 'name': 'Student 2'},
                {'id': 3, 'name': 'Student 3'}
            ]
        })
    except Exception as e:
        print(f"Student list error: {e}")
        return jsonify({
            'status': 'error',
            'message': 'Failed to load student list'
        }), 500