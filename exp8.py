import numpy as np
import matplotlib.pyplot as plt

# Define sampling parameters
fs = 1000
t = np.arange(0, 1, 1/fs)

# Generate two sinusoidal signals
signal = (np.sin(2 * np.pi * 50 * t) +
          0.5 * np.sin(2 * np.pi * 120 * t))

# Add random noise
np.random.seed(42)
noise = np.random.normal(0, 0.5, len(t))
noisy_signal = signal + noise

# Calculate FFT
fft_original = np.fft.fft(signal)
fft_noisy = np.fft.fft(noisy_signal)

# Calculate frequency values
freq = np.fft.fftfreq(len(t), 1/fs)

# Get positive frequencies
mask = freq >= 0
freq = freq[mask]

magnitude_original = np.abs(fft_original[mask]) / len(t)
magnitude_noisy = np.abs(fft_noisy[mask]) / len(t)

# Plot time domain
plt.figure(figsize=(10, 5))
plt.plot(t, signal, label="Original Signal")
plt.plot(t, noisy_signal, alpha=0.5, label="Noisy Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Time Domain Signal")
plt.legend()
plt.grid()
plt.show()

# Plot frequency domain
plt.figure(figsize=(10, 5))
plt.plot(freq, magnitude_original,
         label="Original Spectrum")
plt.plot(freq, magnitude_noisy,
         label="Noisy Spectrum", alpha=0.7)

plt.xlim(0, 200)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Domain Analysis using FFT")
plt.legend()
plt.grid()
plt.show()

# Identify dominant frequencies
peaks = np.argsort(magnitude_noisy[1:])[-5:] + 1

print("Dominant Frequencies:")
print(freq[peaks])