# utils.py - CORRECTED VERSION
from flask import session, redirect, url_for
import hashlib
import secrets
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from config import Config

def login_required(f):
    """Decorator to check if user is logged in"""
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function  # FIXED: was 'decorated_required'

def hash_password(password):
    """Hash a password for storing."""
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, password_hash):
    """Verify a stored password against one provided by user"""
    return hash_password(password) == password_hash

def send_email(to_email, subject, body):
    """Send email using SMTP"""
    try:
        # Email configuration
        msg = MIMEMultipart()
        msg['From'] = Config.EMAIL_CONFIG['email']
        msg['To'] = to_email
        msg['Subject'] = subject
        
        # Add body to email
        msg.attach(MIMEText(body, 'html'))
        
        # Create server
        server = smtplib.SMTP(Config.EMAIL_CONFIG['smtp_server'], Config.EMAIL_CONFIG['smtp_port'])
        server.starttls()
        server.login(Config.EMAIL_CONFIG['email'], Config.EMAIL_CONFIG['password'])
        text = msg.as_string()
        server.sendmail(Config.EMAIL_CONFIG['email'], to_email, text)
        server.quit()
        
        print(f"Email sent to {to_email}")
        return True
    except Exception as e:
        print(f"Email sending failed: {e}")
        return False