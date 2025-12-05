# mall_customers_segmentation_fixed.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("Mall_Customers.csv")

# Print column names to check
print("Columns in dataset:", df.columns)

# Strip spaces from column names
df.columns = df.columns.str.strip()

# -----------------------------
# 2. Exploratory Data Analysis
# -----------------------------
# Check dataset info
print(df.info())

# Check first few rows
print(df.head())

# Gender distribution (adjust column name)
if "Gender" in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x="Gender", data=df, palette="Set2")
    plt.title("Gender Distribution")
    plt.show()
else:
    print("Column 'Gender' not found in dataset.")

# Age distribution
plt.figure(figsize=(6,4))
sns.histplot(df["Age"], bins=10, kde=True, color="skyblue")
plt.title("Age Distribution")
plt.show()

# Annual Income vs Spending Score
plt.figure(figsize=(6,4))
sns.scatterplot(
    x="Annual Income (k$)", 
    y="Spending Score (1-100)", 
    hue="Gender" if "Gender" in df.columns else None, 
    data=df, 
    palette="Set1"
)
plt.title("Income vs Spending Score")
plt.show()

# -----------------------------
# 3. Feature Selection for Clustering
# -----------------------------
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4. Determine Optimal Number of Clusters (Elbow Method)
# -----------------------------
inertia = []
K = range(1,11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K, inertia, 'bo-')
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method to Determine Optimal K")
plt.show()

# -----------------------------
# 5. Fit K-Means Model
# -----------------------------
# Assume optimal clusters = 5
kmeans = KMeans(n_clusters=5, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

# Add cluster info to original dataframe
df["Cluster"] = cluster_labels

# Silhouette Score
sil_score = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette Score: {sil_score:.2f}")

# -----------------------------
# 6. Visualize Clusters
# -----------------------------
plt.figure(figsize=(8,6))
sns.scatterplot(
    x=df["Annual Income (k$)"], 
    y=df["Spending Score (1-100)"], 
    hue=df["Cluster"], 
    palette="Set2", 
    s=100
)
plt.title("Customer Segments (K-Means Clustering)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.show()

# -----------------------------
# 7. Cluster Characteristics
# -----------------------------
cluster_summary = df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean()
print("\nCluster Summary:")
print(cluster_summary)

# Count of customers per cluster
plt.figure(figsize=(6,4))
sns.countplot(x="Cluster", data=df, palette="Set2")
plt.title("Number of Customers per Cluster")
plt.show()
