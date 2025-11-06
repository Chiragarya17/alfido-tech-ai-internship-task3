# Task 3 - NLP: Sentiment Analysis (Alfido Tech AI Internship)
# Author: Chirag Arya

import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download required NLTK data
nltk.download('vader_lexicon')

# Sample text dataset (you can replace with tweets, reviews, etc.)
data = {
    'text': [
        "I love this AI internship at Alfido Tech!",
        "The project tasks are quite challenging but interesting.",
        "I'm not happy with my progress today.",
        "This model performs terribly on my data.",
        "Absolutely fantastic experience working on AI!"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Analyze sentiment
df['compound'] = df['text'].apply(lambda x: sia.polarity_scores(x)['compound'])
df['sentiment'] = df['compound'].apply(lambda x: 'positive' if x > 0 else ('negative' if x < 0 else 'neutral'))

# Display results
print(df)

# Save output
df.to_csv("sentiment_analysis_results.csv", index=False)
print("\nSentiment analysis results saved to 'sentiment_analysis_results.csv'")
