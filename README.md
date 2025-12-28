# Cats vs Dogs Image Classification

This project implements a Convolutional Neural Network (CNN) and a Transfer Learning model (using MobileNetV2) to classify images as either cats or dogs.

## Project Structure

- `train.py`: Main script to train the model.
- `models.py`: Contains the architecture for the Custom CNN and Transfer Learning model.
- `utils.py`: Helper functions for plotting accuracy/loss and confusion matrices.
- `requirements.txt`: List of dependencies.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Dataset**:
    Ensure you have a dataset folder organized as follows:
    ```
    dataset/
    ├── training_set/
    │   ├── cats/
    │   └── dogs/
    └── test_set/
        ├── cats/
        └── dogs/
    ```
    You can download the "Dogs vs. Cats" dataset from Kaggle.

## training

To train the **Custom CNN** model:
```bash
python train.py --model cnn
```

To train the **Transfer Learning** model:
```bash
python train.py --model transfer
```

## Results

After training, the script will generate:
- `accuary_plot.png`: Graphs of training/validation accuracy and loss.
- `confusion_matrix.png`: Heatmap of the confusion matrix.
- `training_log.csv`: CSV file containing epoch-wise metrics.
- Saved models in `.h5` format.
