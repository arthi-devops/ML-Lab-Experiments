import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# Generate bearing vibration signals
np.random.seed(42)

fs = 1000
t = np.arange(0, 1, 1/fs)

normal_signals = []
faulty_signals = []

for i in range(100):
    # Normal bearing signal
    normal = (0.5 * np.sin(2 * np.pi * 50 * t) +
              np.random.normal(0, 0.2 + i * 0.001, len(t)))

    # Faulty bearing signal
    faulty = (0.5 * np.sin(2 * np.pi * 50 * t) +
              0.8 * np.sin(2 * np.pi * 150 * t) +
              np.random.normal(0, 0.4 + i * 0.001, len(t)))

    normal_signals.append(normal)
    faulty_signals.append(faulty)

# Plot sample signals
plt.figure(figsize=(10, 5))
plt.plot(t, normal_signals[0], label="Normal Bearing")
plt.plot(t, faulty_signals[0], label="Faulty Bearing")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Bearing Vibration Signals")
plt.legend()
plt.grid()
plt.show()

# Feature extraction function
def extract_features(signal):
    mean = np.mean(signal)
    variance = np.var(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))

    fft = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(len(signal), 1/fs)

    dominant_frequency = frequencies[np.argmax(fft[1:]) + 1]

    return [mean, variance, rms, peak, dominant_frequency]

# Create feature dataset
features = []
labels = []

for signal in normal_signals:
    features.append(extract_features(signal))
    labels.append(0)

for signal in faulty_signals:
    features.append(extract_features(signal))
    labels.append(1)

# Convert into DataFrame
df = pd.DataFrame(features, columns=[
    "Mean", "Variance", "RMS", "Peak", "Dominant Frequency"
])

df["Condition"] = labels

print("Extracted Features:")
print(df.head())

# Split dataset
X = df.drop("Condition", axis=1)
y = df["Condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict conditions
y_pred = model.predict(X_test)

# Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Faulty"]
).plot()

plt.title("Bearing Fault Detection")
plt.show()