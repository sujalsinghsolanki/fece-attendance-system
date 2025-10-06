import secrets
import sqlite3
from datetime import datetime, timedelta
from flask import Blueprint, request, jsonify, session, redirect, url_for, render_template, current_app as app

from database import get_db_connection
from utils import hash_password, verify_password, send_email
from config import Config

auth_bp = Blueprint('authentication', __name__)

# Access ts and face_attendance from the app context after blueprints are registered
# This is done in app.py by assigning them to auth_bp.ts and auth_bp.face_attendance
# We use a getter function to avoid circular imports if ts/face_attendance are defined in app.py
def get_ts():
    return app.ts

def get_face_attendance():
    return app.face_attendance

def login_required(f):
    """Decorator to check if a user is logged in."""
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

# --- HTML Page Routes ---
@auth_bp.route('/login')
def login():
    return render_template('login.html')

@auth_bp.route('/register')
def register():
    return render_template('register.html')

@auth_bp.route('/forgot-password')
def forgot_password():
    return render_template('forgot_password.html')

@auth_bp.route('/reset-password/<token>')
def reset_password(token):
    return render_template('reset_password.html', token=token)

# --- API Routes ---
@auth_bp.route('/api/login', methods=['POST'])
def api_login():
    try:
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')

        conn = get_db_connection()
        c = conn.cursor()
        c.execute('SELECT id, username, email, password_hash FROM users WHERE username = ? AND is_active = 1', (username,))
        user = c.fetchone()
        conn.close()

        if user and verify_password(password, user['password_hash']):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['email'] = user['email']
            print(f"User {username} logged in successfully.")
            return jsonify({'status': 'success', 'message': 'Login successful'})
        else:
            print(f"Failed login attempt for username: {username}")
            return jsonify({'status': 'error', 'message': 'Invalid username or password'}), 401
    except Exception as e:
        print(f"Login error: {e}")
        return jsonify({'status': 'error', 'message': 'Login failed'}), 500

@auth_bp.route('/api/register', methods=['POST'])
def api_register():
    try:
        data = request.get_json()
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')

        if not all([username, email, password]):
            return jsonify({'status': 'error', 'message': 'All fields are required'}), 400

        password_hash = hash_password(password)

        conn = get_db_connection()
        c = conn.cursor()
        c.execute('INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
                 (username, email, password_hash))
        conn.commit()
        conn.close()
        print(f"User {username} registered successfully.")
        return jsonify({'status': 'success', 'message': 'Registration successful'})
    except sqlite3.IntegrityError:
        print(f"Registration failed: Username '{username}' or email '{email}' already exists.")
        return jsonify({'status': 'error', 'message': 'Username or email already exists'}), 400
    except Exception as e:
        print(f"Registration error: {e}")
        return jsonify({'status': 'error', 'message': 'Registration failed'}), 500

@auth_bp.route('/api/forgot-password', methods=['POST'])
def api_forgot_password():
    try:
        data = request.get_json()
        email = data.get('email')

        conn = get_db_connection()
        c = conn.cursor()
        c.execute('SELECT id FROM users WHERE email = ?', (email,))
        user = c.fetchone()

        if user:
            token = secrets.token_urlsafe(32)
            expires_at = datetime.now() + timedelta(hours=1)

            c.execute('INSERT INTO password_reset_tokens (user_id, token, expires_at) VALUES (?, ?, ?)',
                     (user['id'], token, expires_at))
            conn.commit()

            reset_link = f"{request.url_root}reset-password/{token}"
            email_body = f"""
            <h2>Password Reset Request</h2>
            <p>Click the link below to reset your password:</p>
            <a href="{reset_link}">{reset_link}</a>
            <p>This link will expire in 1 hour.</p>
            """

            send_email(email, "Password Reset - Face Attendance System", email_body)
            print(f"Password reset link sent for email: {email}")
        else:
            print(f"Forgot password request for non-existent email: {email}")

        conn.close()
        # Always return a generic success message to prevent email enumeration
        return jsonify({'status': 'success', 'message': 'If email exists, reset link has been sent'})
    except Exception as e:
        print(f"Forgot password error: {e}")
        return jsonify({'status': 'error', 'message': 'Password reset failed'}), 500

@auth_bp.route('/api/reset-password', methods=['POST'])
def api_reset_password():
    try:
        data = request.get_json()
        token = data.get('token')
        password = data.get('password')

        ts_instance = get_ts() # Get the URLSafeTimedSerializer instance

        conn = get_db_connection()
        c = conn.cursor()
        c.execute('SELECT user_id, expires_at FROM password_reset_tokens WHERE token = ? AND used = 0', (token,))
        token_data = c.fetchone()

        if not token_data:
            print(f"Reset password failed: Invalid or used token '{token}'")
            return jsonify({'status': 'error', 'message': 'Invalid or expired token'}), 400

        expires_at = datetime.fromisoformat(token_data['expires_at'])
        if datetime.now() > expires_at:
            print(f"Reset password failed: Token '{token}' has expired.")
            return jsonify({'status': 'error', 'message': 'Token has expired'}), 400

        password_hash = hash_password(password)
        c.execute('UPDATE users SET password_hash = ? WHERE id = ?', (password_hash, token_data['user_id']))
        c.execute('UPDATE password_reset_tokens SET used = 1 WHERE token = ?', (token,))
        conn.commit()
        conn.close()

        print(f"Password reset successful for user ID: {token_data['user_id']}")
        return jsonify({'status': 'success', 'message': 'Password reset successful'})
    except Exception as e:
        print(f"Reset password error: {e}")
        return jsonify({'status': 'error', 'message': 'Password reset failed'}), 500

@auth_bp.route('/api/logout')
def api_logout():
    """Logout user and clear session - Enhanced version"""
    try:
        user_id = session.get('user_id')
        username = session.get('username')
        
        if user_id:
            # Clear session data
            session.clear()
            print(f"User {username} (ID: {user_id}) logged out successfully.")
            return jsonify({
                'status': 'success', 
                'message': 'Logged out successfully'
            })
        else:
            print("No active session found for logout.")
            return jsonify({
                'status': 'error', 
                'message': 'No active session'
            }), 400
            
    except Exception as e:
        print(f"Logout error: {e}")
        return jsonify({
            'status': 'error', 
            'message': 'Logout failed due to server error'
        }), 500