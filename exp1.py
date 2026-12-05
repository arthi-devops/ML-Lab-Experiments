
# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

# 1. Create Student Dataset
# Store student details such as name, height, weight and marks
data = {
    'Name': ['Arun', 'Bala', 'Charan', 'Divya', 'Esha'],
    'Height': [170, 165, 180, 155, 175],
    'Weight': [60, 55, 75, 50, 65],
    'Marks': [85, 90, 70, 95, 80]
}

# Convert the dataset into a DataFrame
df = pd.DataFrame(data)

# Display the student dataset
print("STUDENT DATASET")
print(df)

# 2. Represent Students as Vectors
# Each student is represented using height, weight and marks
# Each vector contains three dimensions
students = df[['Height', 'Weight', 'Marks']].values

print("\nSTUDENT VECTORS")

# Display the vector of each student
for i in range(len(students)):
    print(df['Name'][i], ":", students[i])

# 3. 2D Scatter Plot
# Visualize students using height and weight
# X-axis represents height and Y-axis represents weight
plt.figure(figsize=(7, 5))

# Plot the student data points
plt.scatter(df['Height'], df['Weight'])

# Display student names beside each point
for i in range(len(df)):
    plt.text(df['Height'][i], df['Weight'][i], df['Name'][i])

# Add labels, title and grid
plt.xlabel("Height (cm)")
plt.ylabel("Weight (kg)")
plt.title("2D Scatter Plot of Students")
plt.grid()

# Display the 2D graph
plt.show()

# 4. 3D Scatter Plot
# Visualize students using height, weight and marks
# X-axis represents height, Y-axis represents weight
# Z-axis represents marks
fig = plt.figure(figsize=(7, 5))

# Create a 3D plotting area
ax = fig.add_subplot(111, projection='3d')

# Plot the student data points
ax.scatter(df['Height'], df['Weight'], df['Marks'])

# Display student names beside each point
for i in range(len(df)):
    ax.text(df['Height'][i], df['Weight'][i],
            df['Marks'][i], df['Name'][i])

# Add labels and title to the graph
ax.set_xlabel("Height (cm)")
ax.set_ylabel("Weight (kg)")
ax.set_zlabel("Marks")
ax.set_title("3D Scatter Plot of Students")

# Display the 3D graph
plt.show()

# 5. Calculate Euclidean Distance
# Calculate the distance between every pair of students
# Euclidean distance measures similarity between two vectors
print("\nEUCLIDEAN DISTANCES")

distances = []

# combinations() generates all possible pairs of students
for (i, j) in combinations(range(len(students)), 2):
    # Calculate Euclidean distance between two student vectors
    distance = np.linalg.norm(students[i] - students[j])
    # Store distance and student names
    distances.append((distance, df['Name'][i], df['Name'][j]))
    # Display the calculated distance
    print(df['Name'][i], "-", df['Name'][j], ":", round(distance, 2))

# 6. Find Most Similar and Dissimilar Student Pairs
# Minimum distance indicates the most similar pair
# Maximum distance indicates the most dissimilar pair
similar = min(distances)
dissimilar = max(distances)

# Display the most similar student pair
print("\nMOST SIMILAR STUDENT PAIR")
print(similar[1], "and", similar[2])
print("Distance:", round(similar[0], 2))

# Display the most dissimilar student pair
print("\nMOST DISSIMILAR STUDENT PAIR")
print(dissimilar[1], "and", dissimilar[2])
print("Distance:", round(dissimilar[0], 2))

# 7. Add an Additional Feature (Attendance)
# Initially calculate distance using three features
# Then add attendance as the fourth feature
# Compare the distances before and after adding the feature
print("\nEFFECT OF ADDING AN ADDITIONAL FEATURE")

# Student A and Student B with three features
A = np.array([170, 60, 85])
B = np.array([165, 55, 90])

# Calculate distance before adding attendance
distance_before = np.linalg.norm(A - B)

# Add attendance as the fourth feature
A = np.append(A, 90)
B = np.append(B, 80)

# Calculate distance after adding attendance
distance_after = np.linalg.norm(A - B)

# Display both distances
print("Distance before adding feature:", round(distance_before, 2))
print("Distance after adding feature:", round(distance_after, 2))
