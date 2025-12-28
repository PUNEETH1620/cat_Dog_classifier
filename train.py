import os
import argparse
import datetime
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from models import create_cnn_model, create_transfer_learning_model
from utils import plot_accuracy, plot_confusion_matrix, save_training_log

# Constants
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10
DATASET_DIR = 'dataset' # Assuming dataset structure: dataset/training_set and dataset/test_set

def load_data(dataset_dir):
    """
    Loads data from the dataset directory using ImageDataGenerator.
    """
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found.")
        print("Please ensure you have a 'dataset' folder with 'training_set' and 'test_set' subfolders.")
        return None, None

    train_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    training_set = train_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'training_set'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary')

    test_set = test_datagen.flow_from_directory(
        os.path.join(dataset_dir, 'test_set'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False) # Important for confusion matrix

    return training_set, test_set

def train(model_type='cnn'):
    print(f"Starting training for {model_type}...")
    training_set, test_set = load_data(DATASET_DIR)
    
    if training_set is None or test_set is None:
        return

    if model_type == 'cnn':
        model = create_cnn_model(input_shape=IMG_SIZE + (3,))
        model_filename = 'cat_dog_cnn_model.h5'
    else:
        model = create_transfer_learning_model(input_shape=IMG_SIZE + (3,))
        model_filename = 'cat_dog_transfer_model.h5'

    # Train
    history = model.fit(
        x=training_set,
        validation_data=test_set,
        epochs=EPOCHS
    )

    # Save artifacts with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save Model
    model.save(f"{model_filename.replace('.h5', '')}_{timestamp}.h5")
    model.save(model_filename) # Overwrite main model file for convenience
    print(f"Model saved as {model_filename}")

    # Plot Accuracy
    plot_accuracy(history, f"accuracy_plot_{timestamp}.png")
    plot_accuracy(history, f"accuracy_plot.png")
    
    # Save Logs
    save_training_log(history, f"training_log_{timestamp}.csv")

    # Evaluate and Confusion Matrix
    print("Evaluating model...")
    predictions = model.predict(test_set)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = test_set.classes
    
    plot_confusion_matrix(y_true, y_pred, f"confusion_matrix_{timestamp}.png")
    plot_confusion_matrix(y_true, y_pred, f"confusion_matrix.png")
    
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Cats vs Dogs Classifier')
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'transfer'],
                        help='Type of model to train: cnn or transfer')
    
    args = parser.parse_args()
    train(model_type=args.model)
