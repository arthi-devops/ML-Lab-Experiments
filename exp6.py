import numpy as np
import matplotlib.pyplot as plt

# Generate random samples
np.random.seed(42)

uniform = np.random.uniform(0, 10, 1000)
normal = np.random.normal(50, 10, 1000)
binomial = np.random.binomial(10, 0.5, 1000)

# Create subplots
plt.figure(figsize=(12, 8))

# Uniform distribution
plt.subplot(2, 2, 1)
plt.hist(uniform, bins=20, edgecolor='black')
plt.title("Uniform Distribution")
plt.xlabel("Values")
plt.ylabel("Frequency")

# Normal distribution
plt.subplot(2, 2, 2)
plt.hist(normal, bins=30, edgecolor='black')
plt.title("Normal Distribution")
plt.xlabel("Values")
plt.ylabel("Frequency")

# Binomial distribution
plt.subplot(2, 2, 3)
values, counts = np.unique(binomial, return_counts=True)
plt.bar(values, counts, edgecolor='black')
plt.title("Binomial Distribution")
plt.xlabel("Number of Successes")
plt.ylabel("Frequency")

# Compare different sample sizes
small = np.random.normal(50, 10, 100)
large = np.random.normal(50, 10, 5000)

plt.subplot(2, 2, 4)
plt.hist(small, bins=20, alpha=0.6, label="100 Samples")
plt.hist(large, bins=30, alpha=0.6, label="5000 Samples")
plt.title("Effect of Sample Size")
plt.xlabel("Values")
plt.ylabel("Frequency")
plt.legend()

plt.tight_layout()
plt.show()

# Display sample statistics
print("Uniform Mean:", np.mean(uniform))
print("Normal Mean:", np.mean(normal))
print("Binomial Mean:", np.mean(binomial))