# attendance_core_updated.py

import os
import csv
import pickle
import time
from datetime import datetime, date, time as dtime
import numpy as np
import face_recognition
from config import Config
from video_stream import VideoStreamWidget
from blink_liveness_detector import BlinkLivenessDetector

# ... (keep all existing functions same - today_dt_for, find_current_slot, etc.)

class FaceAttendanceSystem:
    """Enhanced with blink detection liveness"""
    
    def __init__(self, encodings_path: str = Config.ENCODINGS_PATH) -> None:
        self.encodings_path = encodings_path
        self.known_face_encodings: list[np.ndarray] = []
        self.known_face_names: list[str] = []
        self._load_known_faces_from_pickle()
        
        # Existing variables
        self.session_active = False
        self.expected_start_dt: datetime | None = None
        self.current_slot_id: str = ""
        self.current_faculty = ""
        self.current_subject = ""
        self.csv_filename = ""
        self.marked_attendance: set[str] = set()
        self.camera_widget: VideoStreamWidget | None = None
        
        # NEW: Blink detection integration
        self.blink_detector = BlinkLivenessDetector()
        self.person_blink_status = {}  # Track blink status per person
        self.current_person_being_processed = None
        
        print("Face Attendance System initialized with BLINK DETECTION!")
    
    # Keep all existing methods same (_load_known_faces_from_pickle, start_new_session, etc.)
    
    def process_person_for_blink_attendance(self, name, frame):
        """NEW: Process person for blink-based attendance"""
        if name == "Unknown":
            return False, "Unknown person", frame
            
        # Check if already marked
        if name in self.marked_attendance:
            return False, "Already marked", frame
            
        # If processing different person, reset detector
        if self.current_person_being_processed != name:
            self.blink_detector.reset_blink_counter()
            self.current_person_being_processed = name
            print(f"Started blink detection for: {name}")
        
        # Process frame for blink detection
        liveness_confirmed, blink_count, processed_frame, status_msg = \
            self.blink_detector.process_frame(frame)
        
        # Update person's blink status
        self.person_blink_status[name] = {
            'liveness_confirmed': liveness_confirmed,
            'blink_count': blink_count,
            'status': status_msg,
            'last_update': datetime.now()
        }
        
        # If liveness confirmed and natural pattern
        if liveness_confirmed and self.blink_detector.is_natural_blink_pattern():
            # Mark attendance
            self._mark_attendance(name)
            
            # Reset for next person
            self.blink_detector.reset_blink_counter()
            self.current_person_being_processed = None
            
            return True, "✅ ATTENDANCE MARKED!", processed_frame
        
        return False, status_msg, processed_frame
    
    def get_person_instruction(self, name):
        """Get instruction for current person"""
        if name in self.person_blink_status:
            return self.person_blink_status[name]['status']
        return "Please look at camera and blink naturally"
    
    def reset_blink_detection(self):
        """Reset blink detection system"""
        self.blink_detector.reset_blink_counter()
        self.person_blink_status.clear()
        self.current_person_being_processed = None
        print("Blink detection system reset")
