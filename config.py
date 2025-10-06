import os
from datetime import time as dtime

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'your_super_secret_key_here_change_this_in_production')
    DATABASE = 'attendance.db'
    
    # QR Geolocation Settings
    QR_GEOLOCATION_RADIUS_METERS = 100
    QR_PAGE_LOAD_MAX_AGE = 300
    QR_SUBMISSION_MAX_AGE = 180
    
    # Email Configuration
    EMAIL_CONFIG = {
        'smtp_server': 'smtp.gmail.com',
        'smtp_port': 587,
        'email': 'your_email@gmail.com',
        'password': 'your_app_password',
        'from_name': 'Face Attendance System'
    }

    # Lecture Slots
    LECTURE_SLOTS = [
        {"id": "09:45-10:30", "start": (9, 45), "end": (10, 30)},
        {"id": "10:30-11:25", "start": (10, 30), "end": (11, 25)},
        {"id": "11:30-12:20", "start": (11, 30), "end": (12, 20)},
        {"id": "12:20-13:10", "start": (12, 20), "end": (13, 10)},
        {"id": "13:40-14:30", "start": (13, 40), "end": (14, 30)},
        {"id": "14:30-15:20", "start": (14, 30), "end": (15, 20)},
        {"id": "15:20-16:05", "start": (15, 20), "end": (16, 5)},
        {"id": "16:05-16:50", "start": (16, 5), "end": (16, 50)},
    ]

    # Face Recognition Parameters
    ENCODINGS_PATH = "encodings.pickle"
    FACE_DETECTION_RESOLUTION_FACTOR = 0.25
    PROCESSING_FRAME_INTERVAL = 10
    FACE_RECOGNITION_TOLERANCE = 0.5

    # IP Camera Support - Add your camera URLs here
    IP_CAMERAS = {
        'local_webcam': 0,
        'ip_cam_1': 'http://192.168.1.100:8080/video',
        'ip_cam_2': 'rtsp://admin:password@192.168.1.101:554/stream1',
        'droidcam': 'http://192.168.1.102:4747/video',
    }
    
    # Liveness Detection
    LIVENESS_MODEL_PATH = "models/liveness.model"
    LIVENESS_ENCODER_PATH = "models/liveness_le.pickle"
    LIVENESS_CONFIDENCE_THRESHOLD = 0.7
    ENABLE_LIVENESS_DETECTION = True
    
    # Blink Detection - Optimized for speed
    BLINK_EAR_THRESHOLD = 0.28
    BLINK_CONSEC_FRAMES = 2
    MIN_BLINKS_FOR_ATTENDANCE = 1
    BLINK_TIMEOUT = 8.0

    # config.py - Production settings add karo
class ProductionConfig(Config):
    SECRET_KEY = os.environ.get('SECRET_KEY')  # Environment variable se
    DEBUG = False
    TESTING = False
    
    # Database production settings
    DATABASE = os.environ.get('DATABASE_URL', 'attendance.db')