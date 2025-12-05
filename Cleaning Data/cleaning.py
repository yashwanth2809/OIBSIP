# -------------------------------
# Project: Data Cleaning - NYC Airbnb Open Data
# Author: K Manohar
# -------------------------------

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# STEP 1: Load Dataset
# -------------------------------

# Replace this with your local path or downloaded CSV
file_path = "AB_NYC_2019.csv"  # Example filename
df = pd.read_csv(file_path)

print("✅ Dataset loaded successfully!")
print("Shape of dataset:", df.shape)
print("\n--- First 5 rows ---")
print(df.head())

# -------------------------------
# STEP 2: Basic Info and Summary
# -------------------------------
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# -------------------------------
# STEP 3: Handle Missing Values
# -------------------------------
# Fill missing values in 'reviews_per_month' with 0
if 'reviews_per_month' in df.columns:
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)

# Drop rows with missing latitude/longitude or name/host_name
df.dropna(subset=['name', 'host_name', 'latitude', 'longitude'], inplace=True)

print("\n✅ Missing values handled successfully!")
print(df.isnull().sum())

# -------------------------------
# STEP 4: Remove Duplicates
# -------------------------------
duplicates = df.duplicated().sum()
print(f"\nTotal duplicate rows: {duplicates}")

df.drop_duplicates(inplace=True)
print("✅ Duplicates removed! New shape:", df.shape)

# -------------------------------
# STEP 5: Standardization
# -------------------------------
# Convert host_name and room_type to consistent lowercase
if 'host_name' in df.columns:
    df['host_name'] = df['host_name'].str.lower()

if 'room_type' in df.columns:
    df['room_type'] = df['room_type'].str.title()  # capitalize first letter

# Ensure price is numeric and positive
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df = df[df['price'] > 0]

print("✅ Standardization complete!")

# -------------------------------
# STEP 6: Outlier Detection & Treatment
# -------------------------------
# Detect outliers in 'price' using IQR method
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

before_outliers = df.shape[0]
df = df[(df['price'] >= lower_limit) & (df['price'] <= upper_limit)]
after_outliers = df.shape[0]

print(f"✅ Outliers handled! Removed {before_outliers - after_outliers} rows")

# -------------------------------
# STEP 7: Verify Cleaned Data
# -------------------------------
print("\n--- Cleaned Dataset Info ---")
print(df.info())

print("\n--- Cleaned Data Sample ---")
print(df.head())

# -------------------------------
# STEP 8: Visualizations (Optional)
# -------------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(x=df['price'])
plt.title("Price Distribution after Outlier Removal")
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x='room_type', data=df, palette='Set2')
plt.title("Room Type Distribution")
plt.show()

# -------------------------------
# STEP 9: Save Cleaned Data
# -------------------------------
output_path = "Cleaned_AB_NYC_2019.csv"
df.to_csv(output_path, index=False)

print(f"\n✅ Cleaned dataset saved successfully as '{output_path}'")
