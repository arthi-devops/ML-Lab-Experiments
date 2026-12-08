import numpy as np
import matplotlib.pyplot as plt

# Create a 2x2 transformation matrix
A = np.array([[2, 1],
              [0, 3]])

# Calculate eigenvalues and eigenvectors
values, vectors = np.linalg.eig(A)

print("Transformation Matrix:")
print(A)

print("\nEigenvalues:")
print(values)

print("\nEigenvectors:")
print(vectors)

# Generate test vectors
test_vectors = np.array([[1, 0],
                         [0, 1],
                         [1, 1],
                         [2, 1],
                         [-1, 2]])

# Apply transformation
transformed = test_vectors @ A.T

# Plot original and transformed vectors
plt.figure(figsize=(8, 6))

for i in range(len(test_vectors)):
    plt.quiver(0, 0, test_vectors[i, 0],
               test_vectors[i, 1], angles='xy',
               scale_units='xy', scale=1,
               color='blue')

    plt.quiver(0, 0, transformed[i, 0],
               transformed[i, 1], angles='xy',
               scale_units='xy', scale=1,
               color='red')

# Plot eigenvectors
for i in range(2):
    plt.quiver(0, 0, vectors[0, i] * 4,
               vectors[1, i] * 4, angles='xy',
               scale_units='xy', scale=1,
               color='green')

plt.xlim(-5, 10)
plt.ylim(-5, 10)
plt.grid()
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.title("Eigenvectors and Matrix Transformation")
plt.show()