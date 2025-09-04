# train.py - Model Training Script
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import LearningRateScheduler, ReduceLROnPlateau, EarlyStopping
from sklearn.model_selection import train_test_split

import os
import cv2
from os import walk
import glob as gb
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Configuration
IMG_SIZE = 227
BATCH_SIZE = 5
dataset_dir = 'dataset'  # Change this to your dataset path

def load_dataset(dataset_dir):
    """Load and preprocess the dataset"""
    classes = []
    class_count = []
    sample_no = 0

    # Count samples in each class
    for folder in os.listdir(dataset_dir):
        files = (gb.glob(pathname=str(dataset_dir + '//' + folder + '/*.jpg')) + 
                gb.glob(pathname=str(dataset_dir + '//' + folder + '/*.jpeg')) + 
                gb.glob(pathname=str(dataset_dir + '//' + folder + '/*.png')) + 
                gb.glob(pathname=str(dataset_dir + '//' + folder + '/*.JPG')) + 
                gb.glob(pathname=str(dataset_dir + '//' + folder + '/*.JPEG')))
        classes.append(folder.lower())
        class_count.append(len(files))
        sample_no += len(files)

    # Visualize class distribution
    plt.figure(figsize=(12, 6))
    sns.barplot(x=classes, y=class_count).set_title("Distribution across classes in training set")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig('class_distribution.png')
    plt.show()

    print(f'Total Train Examples = {sample_no}')
    return classes

def preprocess_images(dataset_dir):
    """Load and preprocess images"""
    CATEGORIES = []
    for i in os.listdir(dataset_dir):
        CATEGORIES.append(i)
    print("Categories:", CATEGORIES)

    train_data = []
    
    for c in CATEGORIES:
        path = os.path.join(dataset_dir, c)
        for img in os.listdir(path):
            try:
                img_arr = plt.imread(os.path.join(path, img))
                img_arr = cv2.resize(img_arr, (IMG_SIZE, IMG_SIZE))
                if len(img_arr.shape) == 4:  # Handle RGBA
                    img_arr = cv2.cvtColor(img_arr, cv2.COLOR_RGBA2RGB)
                elif len(img_arr.shape) == 2:  # Handle grayscale
                    img_arr = cv2.cvtColor(img_arr, cv2.COLOR_GRAY2RGB)
                train_data.append([img_arr, CATEGORIES.index(c)])
            except Exception as e:
                print(f"Error loading image {img}: {e}")
                continue

    print(f"Total images loaded: {len(train_data)}")

    # Convert to arrays
    X_train = []
    Y_train = []
    
    for img, label in train_data:
        if img.shape == (IMG_SIZE, IMG_SIZE, 3):
            X_train.append(img)
            Y_train.append(label)

    X_train = np.array(X_train).astype('float32') / 255.0
    Y_train = np.array(Y_train)
    
    return X_train, Y_train, CATEGORIES

def create_model(input_shape, num_classes):
    """Create the CNN model"""
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Conv2D(filters=96, kernel_size=(11,11), strides=(4,4), padding='valid', activation='relu'),
        layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)),
        layers.BatchNormalization(),

        layers.Conv2D(filters=256, kernel_size=(5,5), strides=(1,1), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)),
        layers.BatchNormalization(),

        layers.Conv2D(filters=384, kernel_size=(3,3), strides=(1,1), padding='same', activation='relu'),
        layers.BatchNormalization(),

        layers.Conv2D(filters=384, kernel_size=(3,3), strides=(1,1), padding='same', activation='relu'),
        layers.BatchNormalization(),
        
        layers.Conv2D(filters=256, kernel_size=(3,3), strides=(1,1), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(2,2), strides=(2,2)),
        layers.BatchNormalization(),

        layers.Flatten(),
        layers.Dense(units=4096, activation='relu'),
        layers.Dropout(0.3),
        layers.BatchNormalization(),
        
        layers.Dense(units=4096, activation='relu'),
        layers.Dropout(0.4),
        layers.BatchNormalization(),
        
        layers.Dense(units=num_classes, activation='sigmoid')
    ])
    
    return model

def train_model(X_train, Y_train, categories):
    """Train the model"""
    # Split data
    X_train, X_valid, Y_train, Y_valid = train_test_split(
        X_train, Y_train, test_size=0.2, random_state=42
    )
    
    print("Training set shape:", X_train.shape, Y_train.shape)
    print("Validation set shape:", X_valid.shape, Y_valid.shape)
    
    # Create and compile model
    model = create_model(X_train.shape[1:], len(categories))
    model.summary()
    
    # Setup callbacks
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=3,
        restore_best_weights=True
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.sparse_categorical_crossentropy,
        metrics=['accuracy']
    )
    
    # Train model
    history = model.fit(
        x=X_train, y=Y_train, 
        epochs=10, 
        batch_size=16, 
        validation_data=(X_valid, Y_valid), 
        callbacks=[early_stopping]
    )
    
    # Plot training history
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], 'o-', label='train accuracy')
    plt.plot(history.history['val_accuracy'], 'o-', label='validation accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], 'o-', label='train loss')
    plt.plot(history.history['val_loss'], 'o-', label='validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.ylim([0, 1])
    plt.grid(True)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()
    
    # Save model and categories
    model.save('face_detection_model.h5')
    np.save('categories.npy', categories)
    print("Model saved as 'face_detection_model.h5'")
    print("Categories saved as 'categories.npy'")
    
    return model, history

if __name__ == "__main__":
    # Load and preprocess data
    print("Loading dataset...")
    classes = load_dataset(dataset_dir)
    X_train, Y_train, categories = preprocess_images(dataset_dir)
    
    # Train model
    print("Starting training...")
    model, history = train_model(X_train, Y_train, categories)
    print("Training completed!")