import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Generate 1000 shaft diameter measurements
np.random.seed(42)
data = np.random.normal(10, 0.02, 1000)

# Calculate statistical values
mean = np.mean(data)
variance = np.var(data)
std = np.std(data)

print("Mean:", mean)
print("Variance:", variance)
print("Standard Deviation:", std)

# Define tolerance limits
lower = 9.95
upper = 10.05

# Identify measurements outside tolerance
outside = data[(data < lower) | (data > upper)]

print("\nMeasurements outside tolerance:", len(outside))
print("Measurements within tolerance:", len(data) - len(outside))

# Plot histogram
plt.figure(figsize=(8, 6))

plt.hist(data, bins=30, density=True,
         alpha=0.6, label="Measurements")

# Fit normal distribution
x = np.linspace(min(data), max(data), 200)
y = norm.pdf(x, mean, std)

plt.plot(x, y, label="Normal Distribution")

# Plot tolerance limits
plt.axvline(lower, linestyle='--', label="Lower Limit")
plt.axvline(upper, linestyle='--', label="Upper Limit")

plt.xlabel("Shaft Diameter")
plt.ylabel("Density")
plt.title("Manufacturing Measurement Analysis")
plt.legend()
plt.grid()
plt.show()