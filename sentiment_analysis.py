import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "customer_reviews.csv"
GRAPH_DIR = BASE_DIR / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_FILE)
df.columns = df.columns.str.strip()

# 2. Check and clean data
df = df.drop_duplicates()
df = df.dropna(subset=["Customer_Review", "Rating"])

df["Customer_Review"] = df["Customer_Review"].astype(str).str.strip()
df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df = df.dropna(subset=["Rating"])

# 3. Classify sentiments using ratings
def classify_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating <= 2:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Rating"].apply(classify_sentiment)

# 4. Count sentiments
sentiment_counts = df["Sentiment"].value_counts()
sentiment_order = ["Positive", "Negative", "Neutral"]
sentiment_counts = sentiment_counts.reindex(
    sentiment_order, fill_value=0
)

print("\nSentiment Analysis Results")
print(sentiment_counts)

# 5. Save classified dataset
df.to_csv(BASE_DIR / "classified_reviews.csv", index=False)

# 6. Bar chart
plt.figure(figsize=(8, 5))
sentiment_counts.plot(kind="bar")
plt.title("Positive vs Negative vs Neutral Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "sentiment_bar_chart.png")
plt.close()

# 7. Pie chart
plt.figure(figsize=(7, 7))
plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Sentiment Distribution")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "sentiment_pie_chart.png")
plt.close()

# 8. Word cloud
all_reviews = " ".join(df["Customer_Review"].astype(str))

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    stopwords=None
).generate(all_reviews)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Customer Review Word Cloud")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "wordcloud.png")
plt.close()

# 9. Save summary
summary = pd.DataFrame({
    "Sentiment": sentiment_counts.index,
    "Review_Count": sentiment_counts.values
})

summary["Percentage"] = (
    summary["Review_Count"] / len(df) * 100
).round(2)

summary.to_csv(BASE_DIR / "sentiment_summary.csv", index=False)

# 10. Generate final report
positive = int(sentiment_counts["Positive"])
negative = int(sentiment_counts["Negative"])
neutral = int(sentiment_counts["Neutral"])

report = f"""
CUSTOMER SENTIMENT ANALYSIS REPORT

Total Reviews: {len(df)}

Positive Reviews: {positive}
Negative Reviews: {negative}
Neutral Reviews: {neutral}

Positive Percentage: {positive / len(df) * 100:.2f}%
Negative Percentage: {negative / len(df) * 100:.2f}%
Neutral Percentage: {neutral / len(df) * 100:.2f}%

INSIGHTS:
- Positive reviews show customer satisfaction.
- Negative reviews indicate areas needing improvement.
- Neutral reviews show mixed or average customer experiences.

Classification Method:
Ratings 4-5 = Positive
Ratings 1-2 = Negative
Rating 3 = Neutral

Note:
Sentiment categories are assigned using star ratings.
This is rating-based sentiment classification, not an
independent machine-learning analysis of review text.
"""

with open(BASE_DIR / "Final_Report.txt", "w", encoding="utf-8") as file:
    file.write(report)

print("\nProject completed successfully!")
print("Graphs saved in graphs folder.")
print("Final report and summary created.")
