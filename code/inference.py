# inference.py - Image Prediction Script
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

class FaceDetector:
    def __init__(self, model_path='face_detection_model.h5', categories_path='categories.npy'):
        """Initialize the face detector with trained model"""
        try:
            self.model = keras.models.load_model(model_path)
            self.categories = np.load(categories_path, allow_pickle=True)
            self.face_classifier = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            print(f"Model loaded successfully!")
            print(f"Categories: {self.categories}")
        except Exception as e:
            print(f"Error loading model or categories: {e}")
            raise

    def detect_and_classify_faces(self, image_path, show_image=True, save_result=False):
        """
        Detect faces in an image and classify them
        
        Args:
            image_path: Path to the input image
            show_image: Whether to display the result
            save_result: Whether to save the result image
        """
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not load image from {image_path}")
            return None
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.face_classifier.detectMultiScale(
            gray_image, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(40, 40)
        )

        print(f"Found {len(faces)} face(s) in the image")

        results = []
        
        for i, (x, y, w, h) in enumerate(faces):
            # Draw rectangle around face
            cv2.rectangle(img_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Crop and preprocess face
            crop_image = img[y:y+h, x:x+w]
            resize_img = cv2.resize(crop_image, (227, 227))
            resize_img = cv2.cvtColor(resize_img, cv2.COLOR_BGR2RGB)

            # Prepare for prediction
            input_image = resize_img.astype('float32') / 255.0
            input_image = np.expand_dims(input_image, axis=0)

            # Make prediction
            predictions = self.model.predict(input_image, verbose=0)
            predicted_class = np.argmax(predictions, axis=1)
            confidence = np.max(predictions)
            
            label = self.categories[int(predicted_class)]
            result_text = f"{label} ({confidence:.2f})"
            
            print(f"Face {i+1}: Predicted class: {label}, Confidence: {confidence:.3f}")
            
            # Add text to image
            cv2.putText(img_rgb, result_text, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            results.append({
                'label': label,
                'confidence': confidence,
                'bbox': (x, y, w, h)
            })

        # Display or save result
        if show_image:
            plt.figure(figsize=(12, 8))
            plt.imshow(img_rgb)
            plt.axis('off')
            plt.title(f'Face Detection Results - {len(faces)} face(s) detected')
            plt.show()
        
        if save_result:
            output_path = f"result_{image_path.split('/')[-1]}"
            plt.imsave(output_path, img_rgb)
            print(f"Result saved as {output_path}")

        return results

    def predict_single_face(self, face_image_path):
        """
        Predict class for a single face image (no face detection)
        
        Args:
            face_image_path: Path to face image
        """
        img = cv2.imread(face_image_path)
        if img is None:
            print(f"Error: Could not load image from {face_image_path}")
            return None
            
        # Resize and preprocess
        img = cv2.resize(img, (227, 227))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        input_image = img_rgb.astype('float32') / 255.0
        input_image = np.expand_dims(input_image, axis=0)

        # Make prediction
        predictions = self.model.predict(input_image, verbose=0)
        predicted_class = np.argmax(predictions, axis=1)
        confidence = np.max(predictions)
        
        label = self.categories[int(predicted_class)]
        
        print(f"Predicted class: {label}")
        print(f"Confidence: {confidence:.3f}")
        
        return {
            'label': label,
            'confidence': confidence,
            'predictions': predictions[0]
        }

# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = FaceDetector()
    
    # Example: Detect faces in an image
    # detector.detect_and_classify_faces('test_image.jpg')
    
    # Example: Predict single face
    # result = detector.predict_single_face('single_face.jpg')
    
    print("Face detection system ready!")
    print("Usage:")
    print("1. detector.detect_and_classify_faces('your_image.jpg')")
    print("2. detector.predict_single_face('face_image.jpg')")