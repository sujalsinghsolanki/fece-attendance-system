import cv2
import numpy as np
import dlib
from scipy.spatial import distance as dist
import time
from collections import deque

class BlinkLivenessDetector:
    def __init__(self, predictor_path="shape_predictor_68_face_landmarks.dat"):
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
        
        # Eye landmark indices
        self.LEFT_EYE_START = 42
        self.LEFT_EYE_END = 48
        self.RIGHT_EYE_START = 36
        self.RIGHT_EYE_END = 42
        
        # Blink detection parameters
        self.EYE_AR_THRESH = 0.28
        self.EYE_AR_CONSEC_FRAMES = 2
        self.MIN_BLINKS_FOR_ATTENDANCE = 1
        self.BLINK_TIMEOUT = 8.0
        
        # Tracking variables
        self.blink_counter = 0
        self.total_blinks = 0
        self.consecutive_frames = 0
        self.last_blink_time = None
        self.blink_history = deque(maxlen=5)
        self.ear_history = deque(maxlen=10)
        
        print("Blink Detector Initialized - Single Blink Mode")
        
    def eye_aspect_ratio(self, eye):
        """Calculate Eye Aspect Ratio (EAR)"""
        try:
            # Compute distances between vertical landmarks
            A = dist.euclidean(eye[1], eye[5])
            B = dist.euclidean(eye[2], eye[4])
            
            # Compute distance between horizontal landmarks
            C = dist.euclidean(eye[0], eye[3])
            
            # Calculate EAR with error handling
            if C == 0:
                return 0.5
                
            ear = (A + B) / (2.0 * C)
            return ear
        except:
            return 0.5
    
    def detect_face_landmarks(self, frame):
        """Detect face and extract landmarks"""
        try:
            # Convert to RGB for dlib
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self.detector(rgb_frame, 0)
            
            if len(faces) == 0:
                return None, None
                
            # Use the first detected face
            face = faces[0]
            landmarks = self.predictor(rgb_frame, face)
            
            # Convert to numpy array
            landmarks_np = np.array([(landmarks.part(i).x, landmarks.part(i).y) 
                                    for i in range(68)])
            
            return face, landmarks_np
        except Exception as e:
            print(f"Landmark detection error: {e}")
            return None, None
    
    def check_blink(self, landmarks):
        """Check if person is blinking based on EAR"""
        try:
            # Extract left and right eye coordinates
            left_eye = landmarks[self.LEFT_EYE_START:self.LEFT_EYE_END]
            right_eye = landmarks[self.RIGHT_EYE_START:self.RIGHT_EYE_END]
            
            # Calculate EAR for both eyes
            left_ear = self.eye_aspect_ratio(left_eye)
            right_ear = self.eye_aspect_ratio(right_eye)
            
            # Average EAR with smoothing
            avg_ear = (left_ear + right_ear) / 2.0
            
            # Add to history for smoothing
            self.ear_history.append(avg_ear)
            
            # Use moving average for stability
            if len(self.ear_history) > 0:
                smoothed_ear = np.mean(self.ear_history)
            else:
                smoothed_ear = avg_ear
            
            return smoothed_ear, left_eye, right_eye
        except:
            return 0.5, [], []
    
    def process_frame(self, frame):
        """Process frame for blink detection"""
        current_time = time.time()
        
        face, landmarks = self.detect_face_landmarks(frame)
        
        if landmarks is None:
            return False, 0, frame, "No face detected - Please look at camera"
        
        avg_ear, left_eye, right_eye = self.check_blink(landmarks)
        
        # Draw eye contours for visual feedback
        if len(left_eye) > 0 and len(right_eye) > 0:
            cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1)
        
        # Blink detection logic
        if avg_ear < self.EYE_AR_THRESH:
            self.consecutive_frames += 1
        else:
            # Eye is open - check if we had enough consecutive closed frames
            if self.consecutive_frames >= self.EYE_AR_CONSEC_FRAMES:
                self.total_blinks += 1
                self.blink_history.append(current_time)
                
                # Reset timeout if this is first blink
                if self.total_blinks == 1:
                    self.last_blink_time = current_time
                    print(f"First blink detected! Total: {self.total_blinks}")
                
                # Reset consecutive frames after blink detection
                self.consecutive_frames = 0
            else:
                # Reset if not enough consecutive frames
                self.consecutive_frames = 0
        
        # Check if we need to reset due to timeout
        if (self.last_blink_time and 
            current_time - self.last_blink_time > self.BLINK_TIMEOUT):
            print("Blink timeout - Resetting counter")
            self.reset_blink_counter()
        
        # Display information on frame
        status_text = f"Blinks: {self.total_blinks}/{self.MIN_BLINKS_FOR_ATTENDANCE}"
        cv2.putText(frame, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Single blink confirmation
        liveness_confirmed = self.total_blinks >= self.MIN_BLINKS_FOR_ATTENDANCE
        
        if liveness_confirmed:
            cv2.putText(frame, "BLINK CONFIRMED!", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            status_msg = "Blink detected! Attendance marking..."
        else:
            remaining = self.MIN_BLINKS_FOR_ATTENDANCE - self.total_blinks
            if self.total_blinks == 0:
                status_msg = "Please blink once naturally"
            else:
                status_msg = f"{self.total_blinks}/1 blink detected!"
            
            cv2.putText(frame, status_msg, (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        return liveness_confirmed, self.total_blinks, frame, status_msg
    
    def reset_blink_counter(self):
        """Reset blink tracking variables"""
        self.total_blinks = 0
        self.consecutive_frames = 0
        self.last_blink_time = None
        self.blink_history.clear()
        self.ear_history.clear()
        print("Blink counter reset")
    
    def is_natural_blink_pattern(self):
        """Simplified - Single blink doesn't need pattern checking"""
        return self.total_blinks >= self.MIN_BLINKS_FOR_ATTENDANCE