import os
import csv
import pickle
import time
from datetime import datetime, date, time as dtime
import numpy as np
import face_recognition
import cv2

from config import Config
from video_stream import VideoStreamWidget
from blink_liveness_detector import BlinkLivenessDetector
from liveness_detector import LivenessDetector

def today_dt_for(t: dtime) -> datetime:
    return datetime.combine(date.today(), t)

def find_current_slot(now: datetime = None):
    if now is None:
        now = datetime.now()
    now_t = now.time()
    for s in Config.LECTURE_SLOTS:
        start_time_obj = dtime(*s["start"])
        end_time_obj = dtime(*s["end"])
        if start_time_obj <= now_t < end_time_obj:
            return {"id": s["id"], "start": start_time_obj, "end": end_time_obj}
    return None

def get_slot_by_id(slot_id: str):
    for s in Config.LECTURE_SLOTS:
        if s["id"] == slot_id:
            return {"id": s["id"], "start": dtime(*s["start"]), "end": dtime(*s["end"])}
    return None

class FaceAttendanceSystem:
    def __init__(self, encodings_path: str = Config.ENCODINGS_PATH) -> None:
        self.encodings_path = encodings_path
        self.known_face_encodings: list[np.ndarray] = []
        self.known_face_names: list[str] = []
        self._load_known_faces_from_pickle()

        # Session variables
        self.session_active = False
        self.expected_start_dt: datetime | None = None
        self.current_slot_id: str = ""
        self.current_faculty = ""
        self.current_subject = ""
        self.csv_filename = ""
        self.marked_attendance: set[str] = set()
        self.camera_widget: VideoStreamWidget | None = None
        
        # Liveness detection systems
        self.blink_detector = BlinkLivenessDetector()
        self.liveness_detector = LivenessDetector()
        self.person_blink_status = {}
        self.current_person_being_processed = None
        
        print("Face Attendance System initialized with enhanced liveness detection!")

    def _load_known_faces_from_pickle(self):
        print("[CORE] Loading face encodings...")
        try:
            if not os.path.exists(self.encodings_path):
                print(f"[CORE] Warning: {self.encodings_path} not found")
                self.known_face_encodings = []
                self.known_face_names = []
                return

            with open(self.encodings_path, "rb") as f:
                data = pickle.load(f)
            self.known_face_encodings = data["encodings"]
            self.known_face_names = data["names"]
            print(f"[CORE] Loaded {len(self.known_face_names)} faces")
        except Exception as e:
            print(f"[CORE ERROR] Failed to load encodings: {e}")
            self.known_face_encodings = []
            self.known_face_names = []

    def start_new_session(self, faculty: str, subject: str, camera_source, slot_id: str = None, manual_start_time: str = None):
        try:
            # Clean up any existing camera
            if self.camera_widget:
                self.camera_widget.release()
                self.camera_widget = None
                time.sleep(0.5)  # Give time for cleanup

            # Initialize camera
            try:
                if isinstance(camera_source, str) and not camera_source.isdigit():
                    capture_source = camera_source  # IP camera URL
                else:
                    capture_source = int(camera_source)
            except (ValueError, TypeError):
                capture_source = 0

            print(f"[SESSION] Starting camera: {capture_source}")
            self.camera_widget = VideoStreamWidget(src=capture_source)
            
            if self.camera_widget.thread is None:
                print(f"[SESSION ERROR] Failed to initialize camera")
                return False

            # Wait for camera to be ready
            timeout = 5
            start = time.time()
            while not self.camera_widget.is_connected() and (time.time() - start) < timeout:
                time.sleep(0.1)
            
            if not self.camera_widget.is_connected():
                print("[SESSION ERROR] Camera connection timeout")
                self.camera_widget.release()
                self.camera_widget = None
                return False

            # Slot determination
            slot = None
            if slot_id:
                slot = get_slot_by_id(slot_id)
            if not slot:
                slot = find_current_slot()

            # Start time
            if manual_start_time:
                try:
                    h, m = map(int, manual_start_time.split(":"))
                    self.expected_start_dt = datetime.combine(date.today(), dtime(hour=h, minute=m))
                except:
                    self.expected_start_dt = datetime.now()
            elif slot:
                self.expected_start_dt = today_dt_for(slot["start"])
            else:
                self.expected_start_dt = datetime.now()

            self.current_slot_id = slot["id"] if slot else "NA"
            self.session_active = True
            self.current_faculty, self.current_subject = faculty, subject
            self.marked_attendance.clear()

            # CSV filename
            today_str = date.today().isoformat()
            safe_subject = "".join(c for c in subject if c.isalnum())
            safe_faculty = "".join(c for c in faculty if c.isalnum())
            safe_slot = "".join(c for c in self.current_slot_id if c.isalnum() or c in ("-", "_"))
            self.csv_filename = f"attendance_records/attendance_{safe_subject}_{safe_faculty}_{safe_slot}_{today_str}.csv"
            
            os.makedirs('attendance_records', exist_ok=True)

            # Restore or create CSV
            if os.path.exists(self.csv_filename):
                print(f"[SESSION] Restoring: {self.csv_filename}")
                with open(self.csv_filename, 'r', newline='', encoding='utf-8') as f:
                    csv_reader = csv.reader(f)
                    header = next(csv_reader, None)
                    name_idx = 2
                    if header:
                        try:
                            name_idx = header.index("Student Name")
                        except ValueError:
                            name_idx = 2
                    for row in csv_reader:
                        if row and len(row) > name_idx:
                            self.marked_attendance.add(row[name_idx])
                print(f"[SESSION] Restored {len(self.marked_attendance)} attendees")
            else:
                with open(self.csv_filename, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(["Faculty", "Subject", "Student Name", "Timestamp", "LateMinutes", "Slot"])
                print(f"[SESSION] Created: {self.csv_filename}")

            print("[SESSION] Started successfully")
            return True
            
        except Exception as e:
            print(f"[SESSION ERROR] {e}")
            if self.camera_widget:
                self.camera_widget.release()
                self.camera_widget = None
            return False

    def stop_current_session(self):
        final_attendees = []
        filename = ""
        try:
            if self.session_active:
                final_attendees = sorted(list(self.marked_attendance))
                filename = self.csv_filename

            self.session_active = False
            if self.camera_widget:
                self.camera_widget.release()
                self.camera_widget = None
            
            self.person_blink_status.clear()
            self.current_person_being_processed = None
            
            print("[SESSION] Stopped successfully")
        except Exception as e:
            print(f"[SESSION STOP ERROR] {e}")
        return final_attendees, filename

    def process_person_for_blink_attendance(self, name, frame):
        """Simplified single-blink attendance"""
        if name == "Unknown":
            return False, "Unknown person", frame
            
        if name in self.marked_attendance:
            return False, "Already marked", frame
            
        # Reset detector for new person
        if self.current_person_being_processed != name:
            self.blink_detector.reset_blink_counter()
            self.current_person_being_processed = name
            print(f"Starting blink detection for: {name}")
        
        # Process blink detection
        liveness_confirmed, blink_count, processed_frame, status_msg = \
            self.blink_detector.process_frame(frame)
        
        # Update status
        self.person_blink_status[name] = {
            'liveness_confirmed': liveness_confirmed,
            'blink_count': blink_count,
            'status': status_msg,
            'last_update': datetime.now()
        }
        
        # Mark attendance if single blink confirmed
        if liveness_confirmed:
            self._mark_attendance(name)
            self.blink_detector.reset_blink_counter()
            self.current_person_being_processed = None
            return True, "ATTENDANCE MARKED! (Single Blink)", processed_frame
        
        return False, status_msg, processed_frame

    def get_person_instruction(self, name):
        """Simplified instruction for single blink"""
        if name in self.person_blink_status:
            status = self.person_blink_status[name]
            if status['liveness_confirmed']:
                return "Blink confirmed!"
            elif status['blink_count'] > 0:
                return f"{status['blink_count']}/1 blink detected!"
            else:
                return "Blink once naturally"
        return "Look at camera and blink once"

    def _mark_attendance(self, name: str):
        try:
            if not self.session_active or name == "Unknown" or name in self.marked_attendance:
                return

            self.marked_attendance.add(name)
            now = datetime.now()
            timestamp = now.strftime("%H:%M:%S")
            late_min = 0
            
            if self.expected_start_dt:
                delta_min = int((now - self.expected_start_dt).total_seconds() // 60)
                late_min = max(0, delta_min)

            with open(self.csv_filename, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    self.current_faculty, 
                    self.current_subject, 
                    name, 
                    timestamp, 
                    late_min, 
                    self.current_slot_id
                ])

            print(f"[ATTENDANCE] Marked: {name} in {self.csv_filename}")
        
        except Exception as e:
            print(f"[ATTENDANCE ERROR] {e}")