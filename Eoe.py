import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample
import pywt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the dataset
def load_data():
    left_signals = np.loadtxt('/mnt/data/train_left.txt')
    right_signals = np.loadtxt('/mnt/data/train_right.txt')
    
    labels_left = np.zeros(left_signals.shape[0])  # Label 0 for left
    labels_right = np.ones(right_signals.shape[0])  # Label 1 for right
    
    data = np.vstack((left_signals, right_signals))
    labels = np.hstack((labels_left, labels_right))
    return data, labels

# Step 2: Preprocessing
def preprocess_signal(signal, sampling_rate=176, new_rate=100):
    def bandpass_filter(data, low, high, fs):
        nyquist = 0.5 * fs
        low = low / nyquist
        high = high / nyquist
        b, a = butter(4, [low, high], btype='band')
        return filtfilt(b, a, data)

    # Mean removal
    signal -= np.mean(signal)

    # Bandpass filter
    signal = bandpass_filter(signal, 0.5, 20, sampling_rate)

    # Normalization
    signal = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))

    # Resampling
    signal = resample(signal, int(len(signal) * new_rate / sampling_rate))

    return signal

# Step 3: Feature Extraction
def extract_features(signal):
    coeffs = pywt.wavedec(signal, 'db4', level=4)
    features = []
    for coeff in coeffs:
        features.append(np.mean(coeff))
        features.append(np.std(coeff))
    return np.array(features)

# Main workflow
data, labels = load_data()

# Preprocess all signals
preprocessed_data = np.array([preprocess_signal(sig) for sig in data])

# Extract features
features = np.array([extract_features(sig) for sig in preprocessed_data])

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Step 4: Classification with KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Evaluate the model
predictions = knn.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)
