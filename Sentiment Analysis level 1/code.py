import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
import os  # for creating directories

# -------------------------------
# 1. Load and preprocess dataset
# -------------------------------
df = pd.read_csv('BMW_sales.csv')  # replace with your path

# Inspect dataset
print("Dataset info:\n", df.info())
print("Missing values:\n", df.isnull().sum())

# Fill missing values using ffill
df.ffill(inplace=True)

# Convert 'Year' to datetime if it exists
if 'Year' in df.columns:
    df['Year'] = pd.to_datetime(df['Year'], format='%Y', errors='coerce')

# -------------------------------
# 2. Sentiment Analysis
# -------------------------------
def get_sentiment(text):
    return TextBlob(str(text)).sentiment.polarity

df['Sentiment'] = df['Model'].apply(get_sentiment)

# Categorize sentiment
df['Sentiment_Label'] = df['Sentiment'].apply(
    lambda x: 'Positive' if x > 0 else ('Negative' if x < 0 else 'Neutral')
)

# -------------------------------
# 3. Create directory if not exists
# -------------------------------
output_dir = 'data/processed'
os.makedirs(output_dir, exist_ok=True)

# Save processed dataset
output_path = os.path.join(output_dir, 'bmw_sentiment_analysis.csv')
df.to_csv(output_path, index=False)
print(f"Processed dataset saved at {output_path}")

# -------------------------------
# 4. Visualization
# -------------------------------
sns.set(style="whitegrid")

# Overall sentiment distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Sentiment_Label', palette='Set2')
plt.title('Overall Sentiment Distribution')
plt.savefig(os.path.join(output_dir, 'sentiment_overall.png'), bbox_inches='tight')
plt.show()

# Sentiment by Model
if 'Model' in df.columns:
    plt.figure(figsize=(12,6))
    sns.countplot(data=df, x='Model', hue='Sentiment_Label', palette='Set1')
    plt.title('Sentiment Distribution by Model')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sentiment_by_model.png'), bbox_inches='tight')
    plt.show()

# Sentiment by Region
if 'Region' in df.columns:
    plt.figure(figsize=(12,6))
    sns.countplot(data=df, x='Region', hue='Sentiment_Label', palette='Set3')
    plt.title('Sentiment Distribution by Region')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sentiment_by_region.png'), bbox_inches='tight')
    plt.show()

print("Visualizations saved in data/processed/")
