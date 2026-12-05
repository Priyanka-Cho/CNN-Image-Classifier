# CNN Image Classifier - Fashion MNIST

Built CNN classifier with TensorFlow / Keras on 60,000 Fashion MNIST images.

## Results
- Test Accuracy: 84.54%
- Validation Accuracy: 85.53%
- Test Loss: 0.42

## Model Architecture
- 3 Conv Layers + MaxPooling
- Dense 64 + Dropout 0.5
- Softmax Output (10 classes)

## Techniques Used
- Data Augmentation (RandomFlip, RandomRotation)
- Dropout to reduce overfitting
- Early Stopping

## Evaluation
- Confusion Matrix
- Classification Report
- Error Analysis: Shirt class had lowest F1-score 0.57 due to confusion with T-shirt / Coat

## How to Run
1. Open in Google Colab
2. Run cnn_classifier.py
3. Model trains in ~10 mins on GPU
