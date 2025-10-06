# video_stream.py - WITH IP CAMERA SUPPORT
import cv2
from threading import Thread
import time
import requests

class VideoStreamWidget:
    """
    A class to continuously read frames from a video source (camera/IP camera) in a separate thread
    """
    def __init__(self, src=0):
        print(f"🎥 Initializing camera source: {src}")
        
        self.src = src
        self.capture = None
        self.status = False
        self.frame = None
        self.stopped = False
        self.thread = None
        
        # Check if it's an IP camera URL
        self.is_ip_camera = isinstance(src, str) and (src.startswith('http') or src.startswith('rtsp'))
        
        self.initialize_camera()
    
    def initialize_camera(self):
        """Initialize camera based on source type"""
        try:
            if self.is_ip_camera:
                print(f"🌐 Connecting to IP Camera: {self.src}")
                # For IP cameras - add timeout and buffer settings
                self.capture = cv2.VideoCapture(self.src)
                
                # IP camera specific settings
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.capture.set(cv2.CAP_PROP_FPS, 15)
                self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                
                # Test connection
                test_success, test_frame = self.capture.read()
                if not test_success:
                    print(f"❌ IP Camera connection failed: {self.src}")
                    self.thread = None
                    return
                    
            else:
                # Local webcam
                print(f"📷 Connecting to Local Camera: {self.src}")
                self.capture = cv2.VideoCapture(int(self.src))
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.capture.set(cv2.CAP_PROP_FPS, 15)
            
            if not self.capture.isOpened():
                print(f"❌ Could not open camera: {self.src}")
                self.thread = None
                return
            
            # Start the thread
            self.thread = Thread(target=self.update, args=())
            self.thread.daemon = True
            self.thread.start()
            
            print(f"✅ Camera initialized successfully: {self.src}")
            
        except Exception as e:
            print(f"❌ Camera initialization error: {e}")
            self.thread = None
    
    def update(self):
        """Continuously read frames from the camera"""
        while not self.stopped:
            try:
                if self.capture and self.capture.isOpened():
                    (self.status, self.frame) = self.capture.read()
                    
                    # For IP cameras, if frame fails, try to reconnect
                    if not self.status and self.is_ip_camera:
                        print("🔄 IP Camera disconnected, attempting reconnect...")
                        self.capture.release()
                        time.sleep(2)
                        self.initialize_camera()
                        break
                        
            except Exception as e:
                print(f"❌ Camera update error: {e}")
                if self.is_ip_camera:
                    time.sleep(1)  # Wait before retry for IP cameras
                break
    
    def read(self):
        """Returns the latest frame"""
        try:
            if self.frame is not None:
                return self.status, self.frame.copy()
        except Exception as e:
            print(f"❌ Camera read error: {e}")
        return False, None
    
    def release(self):
        """Release camera resources"""
        try:
            self.stopped = True
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=2)
            if self.capture and self.capture.isOpened():
                self.capture.release()
            print(f"✅ Camera released: {self.src}")
        except Exception as e:
            print(f"❌ Camera release error: {e}")
    
    def is_connected(self):
        """Check if camera is connected"""
        return self.capture is not None and self.capture.isOpened()