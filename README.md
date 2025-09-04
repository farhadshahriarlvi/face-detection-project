Face Detection and Classification Project
A deep learning project for face detection and classification using TensorFlow and OpenCV. This project implements a CNN-based approach for detecting and classifying faces in images and real-time video streams.

🚀 Features
Face Detection: Uses Haar Cascade classifiers for accurate face detection
Face Classification: CNN-based classification using a custom AlexNet-inspired architecture
Real-time Processing: Live webcam feed processing with real-time predictions
Batch Training: Efficient training pipeline with data augmentation
Multiple Input Formats: Support for various image formats (JPG, PNG, JPEG)
📁 Project Structure
face-detection-project/
│
├── train.py              # Model training script
├── inference.py          # Image prediction script
├── webcam_demo.py         # Real-time webcam demo
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
│
├── dataset/              # Training dataset (create this folder)
│   ├── class1/
│   ├── class2/
│   └── ...
│
├── models/               # Saved models (created after training)
│   ├── face_detection_model.h5
│   └── categories.npy
│
└── results/              # Output images and plots
    ├── class_distribution.png
    ├── training_history.png
    └── test_results/
🛠️ Installation
Clone the repository:
bash
git clone https://github.com/yourusername/face-detection-project.git
cd face-detection-project
Create a virtual environment:
bash
python -m venv face_detection_env
source face_detection_env/bin/activate  # On Windows: face_detection_env\Scripts\activate
Install dependencies:
bash
pip install -r requirements.txt
📊 Dataset Setup
Create a dataset folder in the project root
Organize your images in subfolders by class:
dataset/
├── person1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── person2/
│   ├── image1.jpg
│   └── ...
└── person3/
    └── ...
🏃‍♂️ Usage
1. Training the Model
bash
python train.py
This will:

Load and preprocess your dataset
Create and train the CNN model
Save the trained model as face_detection_model.h5
Generate training visualizations
2. Image Prediction
bash
python inference.py
Example usage in the script:

python
from inference import FaceDetector

# Initialize detector
detector = FaceDetector()

# Detect faces in an image
results = detector.detect_and_classify_faces('test_image.jpg')

# Predict single face image
result = detector.predict_single_face('face_crop.jpg')
3. Real-time Webcam Demo
bash
python webcam_demo.py
Controls:

'q': Quit the application
's': Save screenshot
SPACE: Capture single photo (in capture mode)
ESC: Cancel capture
🏗️ Model Architecture
The CNN model is based on AlexNet architecture with the following layers:

Conv2D Layer 1: 96 filters, 11x11 kernel, stride 4
Conv2D Layer 2: 256 filters, 5x5 kernel
Conv2D Layer 3: 384 filters, 3x3 kernel
Conv2D Layer 4: 384 filters, 3x3 kernel
Conv2D Layer 5: 256 filters, 3x3 kernel
Dense Layers: 4096 → 4096 → num_classes
Regularization: Batch normalization and dropout
📈 Performance
Input Size: 227x227x3 RGB images
Training: Adam optimizer with learning rate 0.001
Regularization: Dropout (0.3, 0.4) and Batch Normalization
Early Stopping: Monitors validation accuracy with patience of 3
🔧 Configuration
Key parameters can be modified in the scripts:

python
# train.py
IMG_SIZE = 227        # Input image size
BATCH_SIZE = 16       # Training batch size
EPOCHS = 10           # Maximum training epochs

# inference.py
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for predictions

# webcam_demo.py
SCALE_FACTOR = 1.1    # Face detection scale factor
MIN_NEIGHBORS = 5     # Face detection neighbors
📝 Results
The project generates several output files:

class_distribution.png: Dataset class distribution
training_history.png: Training accuracy and loss curves
face_detection_model.h5: Trained model weights
categories.npy: Class labels mapping
🚀 Future Improvements
 Add data augmentation during training
 Implement transfer learning with pre-trained models
 Add support for multiple face tracking
 Improve real-time performance optimization
 Add face recognition capabilities
 Implement model quantization for mobile deployment
🤝 Contributing
Fork the repository
Create a feature branch (git checkout -b feature/new-feature)
Commit your changes (git commit -am 'Add new feature')
Push to the branch (git push origin feature/new-feature)
Create a Pull Request
📄 License
This project is licensed under the MIT License - see the LICENSE file for details.