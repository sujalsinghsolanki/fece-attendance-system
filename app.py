import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import ssl
import sqlite3
from flask import Flask, redirect, url_for, session, request
from flask_cors import CORS
from itsdangerous import URLSafeTimedSerializer
import cv2

from config import Config
from database import init_db
from attendance_core import FaceAttendanceSystem
from utils import hash_password

from auth_routes import auth_bp
from main_routes import main_bp
from qr_routes import qr_bp
from student_routes import student_bp
from records_routes import records_bp

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config.from_object(Config)
app.config['ENV'] = 'development'

CORS(app, resources={r"/api/*": {"origins": "*"}})
ts = URLSafeTimedSerializer(app.config['SECRET_KEY'])
app.ts = ts

init_db()

try:
    print("[INIT] Loading face detection models...")
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    LIVENESS_MODEL_DIR = os.path.join(BASE_DIR, "liveness_model")
    os.makedirs(LIVENESS_MODEL_DIR, exist_ok=True)
    
    protoPath = os.path.join(LIVENESS_MODEL_DIR, "deploy.prototxt")
    modelPath = os.path.join(LIVENESS_MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
    
    if os.path.exists(protoPath) and os.path.exists(modelPath):
        app.face_net = cv2.dnn.readNet(protoPath, modelPath)
        print("[INIT] Face detection models loaded")
    else:
        app.face_net = None
        print("[INIT] Face detection models not found")
        
except Exception as e:
    print(f"[ERROR] Model loading failed: {e}")
    app.face_net = None

face_attendance = FaceAttendanceSystem()
app.face_attendance = face_attendance

app.register_blueprint(auth_bp)
app.register_blueprint(main_bp)
app.register_blueprint(qr_bp)
app.register_blueprint(student_bp)
app.register_blueprint(records_bp)

def login_required(f):
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

app.login_required = login_required

@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('main.dashboard'))
    return redirect(url_for('authentication.login'))

if __name__ == '__main__':
    print("[STARTUP] Starting Face Attendance System...")
    
    os.makedirs('static/student_photos', exist_ok=True)
    os.makedirs('attendance_records', exist_ok=True)
    os.makedirs('dataset', exist_ok=True)
    
    conn = None
    try:
        conn = sqlite3.connect(Config.DATABASE)
        c = conn.cursor()
        c.execute('SELECT id FROM users WHERE username = ?', ('admin',))
        if c.fetchone() is None:
            c.execute('INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
                      ('admin', 'admin@test.com', hash_password('admin123')))
            conn.commit()
            print("[SETUP] Default admin user created: username=admin, password=admin123")
        else:
            print("[SETUP] Admin user already exists")
    except Exception as e:
        print(f"[ERROR] User creation failed: {e}")
    finally:
        if conn:
            conn.close()
    
    cert_path = 'cert.pem'
    key_path = 'key.pem'
    
    if os.path.exists(cert_path) and os.path.exists(key_path):
        print("[STARTUP] Starting with HTTPS")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert_path, key_path)
        app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False, ssl_context=context)
    else:
        print("[STARTUP] Starting with HTTP (SSL certificates not found)")
        app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)