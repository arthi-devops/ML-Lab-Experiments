
import numpy as np
import matplotlib.pyplot as plt

# 1. Generate 2D points
points = np.array([
    [1, 1],
    [2, 1],
    [2, 3],
    [1, 3],
    [1, 1]
])

# 2. Define transformation matrices

# Rotation by 45 degrees
theta = np.radians(45)
R = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])

# Scaling
S = np.array([
    [2, 0],
    [0, 1.5]
])

# Reflection about X-axis
F = np.array([
    [1, 0],
    [0, -1]
])

# Shear transformation
H = np.array([
    [1, 1],
    [0, 1]
])

# 3. Apply transformations
rotated = points @ R.T
scaled = points @ S.T
reflected = points @ F.T
sheared = points @ H.T

# 4. Plot original and transformed points
transformations = [
    ("Rotation", rotated),
    ("Scaling", scaled),
    ("Reflection", reflected),
    ("Shear", sheared)
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, (name, transformed) in zip(axes.flatten(), transformations):
    ax.plot(points[:, 0], points[:, 1], 'bo-', label="Original")
    ax.plot(transformed[:, 0], transformed[:, 1], 'ro-', label=name)
    ax.set_title(name)
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.grid(True)
    ax.legend()
    ax.axis("equal")

plt.tight_layout()
plt.show()

# 5. Display transformed coordinates
print("Original Points:\n", points)
print("\nRotated Points:\n", rotated)
print("\nScaled Points:\n", scaled)
print("\nReflected Points:\n", reflected)
print("\nSheared Points:\n", sheared)
