# -------------------------------------------------------------
# Project: Unveiling the Android App Market - Google Play Store Data Analysis
# Author: K Manohar
# -------------------------------------------------------------

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from wordcloud import WordCloud

# -------------------------------------------------------------
# STEP 1: Load the Dataset
# -------------------------------------------------------------
# Download dataset from: https://www.kaggle.com/lava18/google-play-store-apps
# (File: Google-Playstore.csv)
file_path = "apps.csv"
df = pd.read_csv(file_path)

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("\n--- First 5 Rows ---")
print(df.head())

# -------------------------------------------------------------
# STEP 2: Data Cleaning & Preparation
# -------------------------------------------------------------
# Remove duplicates
df.drop_duplicates(inplace=True)

# Drop rows with missing important columns
df.dropna(subset=['Rating', 'Category', 'Installs', 'Size', 'Type', 'Price'], inplace=True)

# Clean and convert 'Installs' to numeric
df['Installs'] = df['Installs'].str.replace('[+,]', '', regex=True).astype(int)

# Clean and convert 'Price' to numeric (remove $ and handle text)
def clean_price(price):
    if isinstance(price, str):
        price = price.replace('$', '').strip()
        if price.lower() in ['everyone', 'free', '0', 'nan']:
            return 0.0
        try:
            return float(price)
        except ValueError:
            return 0.0
    elif pd.isna(price):
        return 0.0
    return float(price)

df['Price'] = df['Price'].apply(clean_price)

# Add a new column to indicate free vs paid apps
df['Is_Free'] = df['Price'].apply(lambda x: True if x == 0.0 else False)

# Convert 'Size' column to numeric (MB)
def size_to_mb(size):
    if 'M' in str(size):
        return float(size.replace('M', ''))
    elif 'k' in str(size):
        return float(size.replace('k', '')) / 1024
    else:
        return np.nan

df['Size_MB'] = df['Size'].apply(size_to_mb)
df['Size_MB'].fillna(df['Size_MB'].mean(), inplace=True)

# Convert 'Rating' to float
df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
df.dropna(subset=['Rating'], inplace=True)

print("\n✅ Data cleaning complete!")
print("Dataset shape after cleaning:", df.shape)

# -------------------------------------------------------------
# STEP 3: Category Exploration
# -------------------------------------------------------------
plt.figure(figsize=(10, 5))
top_categories = df['Category'].value_counts().head(10)
sns.barplot(x=top_categories.values, y=top_categories.index, palette="viridis")
plt.title("Top 10 App Categories on Google Play Store")
plt.xlabel("Number of Apps")
plt.ylabel("Category")
plt.show()

# -------------------------------------------------------------
# STEP 4: Metrics Analysis (Ratings, Installs, Price)
# -------------------------------------------------------------
# Average Rating per Category
plt.figure(figsize=(10, 6))
rating_by_cat = df.groupby('Category')['Rating'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=rating_by_cat.values, y=rating_by_cat.index, palette="crest")
plt.title("Top 10 Categories by Average Rating")
plt.xlabel("Average Rating")
plt.ylabel("Category")
plt.show()

# Most Installed Categories
plt.figure(figsize=(10, 6))
installs_by_cat = df.groupby('Category')['Installs'].sum().sort_values(ascending=False).head(10)
sns.barplot(x=installs_by_cat.values, y=installs_by_cat.index, palette="magma")
plt.title("Top 10 Categories by Total Installs")
plt.xlabel("Total Installs")
plt.ylabel("Category")
plt.show()

# Price distribution
plt.figure(figsize=(8, 4))
sns.histplot(df[df['Price'] > 0]['Price'], bins=40, color='teal')
plt.title("Distribution of Paid App Prices")
plt.xlabel("Price ($)")
plt.show()

# Free vs Paid Apps Count
plt.figure(figsize=(6, 4))
sns.countplot(x='Is_Free', data=df, palette='pastel')
plt.title("Distribution of Free vs Paid Apps")
plt.xlabel("Is Free?")
plt.ylabel("Number of Apps")
plt.xticks([0, 1], ['Paid', 'Free'])
plt.show()

# -------------------------------------------------------------
# STEP 5: Sentiment Analysis (if reviews dataset available)
# -------------------------------------------------------------
# Download review dataset: https://www.kaggle.com/lava18/google-play-store-apps
try:
    reviews_df = pd.read_csv("user_reviews.csv")
    print("✅ Reviews dataset loaded!")

    # Drop missing sentiment values
    reviews_df.dropna(subset=['Sentiment'], inplace=True)

    sentiment_counts = reviews_df['Sentiment'].value_counts()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette='pastel')
    plt.title("User Review Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.show()

    # WordCloud of user feedback
    all_reviews = ' '.join(reviews_df['Translated_Review'].dropna().astype(str))
    wc = WordCloud(width=800, height=400, background_color='white').generate(all_reviews)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title("Most Common Words in User Reviews", fontsize=14)
    plt.show()

except FileNotFoundError:
    print("⚠️ Reviews dataset not found — skipping sentiment analysis step.")

# -------------------------------------------------------------
# STEP 6: Correlation & Insights
# -------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.heatmap(df[['Rating', 'Installs', 'Size_MB', 'Price']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation between Key Features")
plt.show()

# -------------------------------------------------------------
# STEP 7: Save Cleaned Dataset
# -------------------------------------------------------------
df.to_csv("Cleaned_GooglePlayStore.csv", index=False)
print("\n✅ Cleaned dataset saved successfully as 'Cleaned_GooglePlayStore.csv'")
print("🎯 Project completed successfully!")
