# liveness_detector.py

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Activation
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.preprocessing import LabelEncoder
import pickle
import os

class LivenessNet:
    @staticmethod
    def build(width, height, depth, classes):
        model = Sequential()
        inputShape = (height, width, depth)
        
        # Enhanced model architecture
        model.add(Conv2D(32, (3, 3), padding="same", input_shape=inputShape))
        model.add(Activation("relu"))
        model.add(BatchNormalization())
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Dropout(0.25))

        model.add(Conv2D(64, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(BatchNormalization())
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Dropout(0.25))

        model.add(Conv2D(128, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(BatchNormalization())
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Dropout(0.25))

        model.add(Flatten())
        model.add(Dense(512))
        model.add(Activation("relu"))
        model.add(BatchNormalization())
        model.add(Dropout(0.5))

        model.add(Dense(classes))
        model.add(Activation("softmax"))
        
        return model

class UniversalLivenessDetector:
    def __init__(self, model_path=None, le_path=None):
        self.model = None
        self.le = None
        self.model_path = model_path or "models/liveness.model"
        self.le_path = le_path or "models/liveness_le.pickle"
        
        # Multiple detection methods
        self.detection_methods = ['deep_learning', 'texture_analysis', 'motion_analysis']
        
        if os.path.exists(self.model_path) and os.path.exists(self.le_path):
            self.load_model()
    
    def load_model(self):
        """Load the trained liveness detection model"""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            with open(self.le_path, "rb") as f:
                self.le = pickle.load(f)
            print("Liveness model loaded successfully")
        except Exception as e:
            print(f"Error loading liveness model: {e}")
    
    def preprocess_frame(self, frame, camera_type='webcam'):
        """Preprocess frame based on camera type"""
        # Resize and normalize
        frame = cv2.resize(frame, (224, 224))
        
        # Camera-specific preprocessing
        if camera_type == 'ipcam':
            # Enhance contrast for IP cameras
            frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=10)
        elif camera_type == 'cctv':
            # Reduce noise for CCTV footage
            frame = cv2.medianBlur(frame, 3)
        
        # Convert to float and normalize
        frame = frame.astype("float") / 255.0
        frame = img_to_array(frame)
        frame = np.expand_dims(frame, axis=0)
        
        return frame
    
    def texture_analysis(self, face_roi):
        """Analyze texture patterns for liveness"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            
            # Calculate LBP (Local Binary Patterns)
            lbp = self.calculate_lbp(gray)
            
            # Analyze texture uniformity (real faces have more uniform texture)
            hist, _ = np.histogram(lbp.ravel(), bins=256)
            hist = hist.astype("float")
            hist /= (hist.sum() + 1e-7)
            
            # Calculate entropy (measure of texture complexity)
            entropy = -np.sum(hist * np.log2(hist + 1e-7))
            
            # Real faces typically have lower entropy (more uniform)
            return entropy < 6.0  # Threshold can be adjusted
        except:
            return True  # Fallback to true on error
    
    def calculate_lbp(self, image):
        """Calculate Local Binary Patterns"""
        height, width = image.shape
        lbp = np.zeros_like(image)
        
        for i in range(1, height-1):
            for j in range(1, width-1):
                center = image[i, j]
                code = 0
                code |= (image[i-1, j-1] >= center) << 7
                code |= (image[i-1, j] >= center) << 6
                code |= (image[i-1, j+1] >= center) << 5
                code |= (image[i, j+1] >= center) << 4
                code |= (image[i+1, j+1] >= center) << 3
                code |= (image[i+1, j] >= center) << 2
                code |= (image[i+1, j-1] >= center) << 1
                code |= (image[i, j-1] >= center) << 0
                lbp[i, j] = code
                
        return lbp
    
    def motion_analysis(self, previous_frame, current_frame):
        """Analyze motion patterns for liveness"""
        if previous_frame is None:
            return True  # First frame, can't analyze motion
        
        try:
            # Calculate optical flow
            prev_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 
                                              0.5, 3, 15, 3, 5, 1.2, 0)
            
            # Calculate magnitude of motion
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
            avg_motion = np.mean(magnitude)
            
            # Real faces typically show subtle, natural motion
            return 0.1 < avg_motion < 5.0  # Threshold range
        except:
            return True  # Fallback to true on error
    
    def detect_liveness_universal(self, face_roi, previous_frame=None, camera_type='webcam'):
        """
        Enhanced liveness detection that works with all camera types
        Returns: (is_real, confidence, method_used)
        """
        results = []
        confidences = []
        
        # Method 1: Deep Learning
        if self.model is not None:
            try:
                processed_frame = self.preprocess_frame(face_roi, camera_type)
                preds = self.model.predict(processed_frame, verbose=0)[0]
                j = np.argmax(preds)
                label = self.le.classes_[j]
                confidence = preds[j]
                
                results.append(label == "real")
                confidences.append(confidence)
            except Exception as e:
                print(f"DL liveness error: {e}")
        
        # Method 2: Texture Analysis
        try:
            texture_result = self.texture_analysis(face_roi)
            results.append(texture_result)
            confidences.append(0.7 if texture_result else 0.3)  # Confidence estimate
        except Exception as e:
            print(f"Texture analysis error: {e}")
        
        # Method 3: Motion Analysis (if previous frame available)
        if previous_frame is not None:
            try:
                motion_result = self.motion_analysis(previous_frame, face_roi)
                results.append(motion_result)
                confidences.append(0.6 if motion_result else 0.4)  # Confidence estimate
            except Exception as e:
                print(f"Motion analysis error: {e}")
        
        # Combine results (majority voting with confidence weighting)
        if results:
            # Weighted average based on confidence
            weighted_sum = sum(r * c for r, c in zip(results, confidences))
            total_confidence = sum(confidences)
            
            final_confidence = weighted_sum / total_confidence if total_confidence > 0 else 0.5
            is_real = final_confidence > 0.5
            
            return is_real, final_confidence, 'multi_method'
        else:
            # Fallback if no methods worked
            return True, 0.5, 'fallback'

# Backward compatibility
class LivenessDetector(UniversalLivenessDetector):
    def detect_liveness(self, face_roi):
        """Legacy method for backward compatibility"""
        is_real, confidence, _ = self.detect_liveness_universal(face_roi)
        return is_real, confidence