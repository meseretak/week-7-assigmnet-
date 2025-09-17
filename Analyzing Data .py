# Analyzing Data with Pandas and Visualizing Results with Matplotlib

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

# Load the Iris dataset from sklearn
iris_sklearn = load_iris()
df = pd.DataFrame(data=iris_sklearn.data, columns=iris_sklearn.feature_names)
df['species'] = pd.Categorical.from_codes(iris_sklearn.target, iris_sklearn.target_names)

# Display first 5 rows
print("First 5 rows of the dataset:")
print(df.head())

# Check data types and missing values
print("\nData types and missing values:")
print(df.info())
print(df.isnull().sum())

# No missing values in Iris dataset; if there were, we could fill/drop:
# df.fillna(method='ffill', inplace=True)

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

# Basic statistics of numerical columns
print("\nStatistical summary:")
print(df.describe())

# Group by species and compute mean of numerical columns
species_mean = df.groupby('species').mean()
print("\nMean values by species:")
print(species_mean)

# Observations
print("\nObservations:")
print("- Versicolor has moderate measurements compared to setosa (smaller) and virginica (larger).")
print("- Sepal width varies less across species than petal length or petal width.")

# -------------------------------
# Task 3: Data Visualization
# -------------------------------

# 1. Line chart: trend of sepal length across samples
plt.figure(figsize=(8, 4))
plt.plot(df.index, df['sepal length (cm)'], marker='o', linestyle='-', color='b')
plt.title("Sepal Length Trend Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.grid(True)
plt.show()

# 2. Bar chart: average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x=species_mean.index, y=species_mean['petal length (cm)'], palette='viridis')
plt.title("Average Petal Length per Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram: distribution of sepal width
plt.figure(figsize=(6, 4))
plt.hist(df['sepal width (cm)'], bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: relationship between sepal length and petal length
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='Set1')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()
