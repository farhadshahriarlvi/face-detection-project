# webcam_demo.py - Real-time Face Detection with Webcam
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import time

class RealTimeFaceDetector:
    def __init__(self, model_path='face_detection_model.h5', categories_path='categories.npy'):
        """Initialize the real-time face detector"""
        try:
            self.model = keras.models.load_model(model_path)
            self.categories = np.load(categories_path, allow_pickle=True)
            self.face_classifier = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            print("Real-time face detector initialized!")
            print(f"Categories: {self.categories}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def start_webcam_detection(self):
        """Start real-time face detection using webcam"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Starting webcam... Press 'q' to quit, 's' to save screenshot")
        
        frame_count = 0
        fps_start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate FPS
            frame_count += 1
            if frame_count >= 10:
                fps = frame_count / (time.time() - fps_start_time)
                frame_count = 0
                fps_start_time = time.time()
            else:
                fps = 0
            
            # Detect and classify faces
            processed_frame = self.process_frame(frame)
            
            # Add FPS counter
            if fps > 0:
                cv2.putText(processed_frame, f'FPS: {fps:.1f}', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Real-time Face Detection', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                filename = f'screenshot_{int(time.time())}.jpg'
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved as {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam detection stopped")

    def process_frame(self, frame):
        """Process a single frame for face detection and classification"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract and preprocess face
            face_roi = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (227, 227))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            face_normalized = face_rgb.astype('float32') / 255.0
            face_batch = np.expand_dims(face_normalized, axis=0)
            
            try:
                # Make prediction
                predictions = self.model.predict(face_batch, verbose=0)
                predicted_class = np.argmax(predictions)
                confidence = np.max(predictions)
                
                label = self.categories[predicted_class]
                
                # Only show prediction if confidence is above threshold
                if confidence > 0.5:
                    text = f"{label}: {confidence:.2f}"
                    color = (0, 255, 0)  # Green for confident predictions
                else:
                    text = f"Unknown: {confidence:.2f}"
                    color = (0, 0, 255)  # Red for uncertain predictions
                
                # Add text background for better visibility
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(frame, (x, y - 35), (x + text_size[0], y - 5), color, -1)
                cv2.putText(frame, text, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
            except Exception as e:
                print(f"Prediction error: {e}")
                cv2.putText(frame, "Error", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Add instructions
        cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame

    def capture_and_predict(self, save_image=True):
        """Capture a single photo and make prediction"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Position yourself and press SPACE to capture, ESC to cancel")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Show preview
            cv2.imshow('Capture Preview - Press SPACE to capture', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # Space key
                # Process the captured frame
                result_frame = self.process_frame(frame.copy())
                
                if save_image:
                    filename = f'captured_{int(time.time())}.jpg'
                    cv2.imwrite(filename, result_frame)
                    print(f"Image saved as {filename}")
                
                # Show result
                cv2.imshow('Capture Result', result_frame)
                cv2.waitKey(0)  # Wait for any key press
                break
            elif key == 27:  # Escape key
                break
        
        cap.release()
        cv2.destroyAllWindows()

# Example usage
if __name__ == "__main__":
    try:
        detector = RealTimeFaceDetector()
        
        print("\nChoose an option:")
        print("1. Start real-time webcam detection")
        print("2. Capture single photo and predict")
        print("Enter your choice (1 or 2): ", end="")
        
        choice = input()
        
        if choice == "1":
            detector.start_webcam_detection()
        elif choice == "2":
            detector.capture_and_predict()
        else:
            print("Invalid choice!")
            
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have:")
        print("1. face_detection_model.h5 file")
        print("2. categories.npy file")
        print("3. Working webcam")