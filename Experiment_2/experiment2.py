from transformers import pipeline

print("Loading pretrained models...")

# Sentiment Analysis Pipeline
sentiment_analyzer = pipeline("sentiment-analysis")

# Zero-shot Document Classification Pipeline
classifier = pipeline("zero-shot-classification")

# -----------------------------
# Sentiment Analysis
# -----------------------------
text = input("Enter text for sentiment analysis: ")

sentiment_result = sentiment_analyzer(text)

print("\nSentiment Analysis Result")
print("Label :", sentiment_result[0]["label"])
print("Confidence :", round(sentiment_result[0]["score"], 4))

# -----------------------------
# Document Classification
# -----------------------------
document = input("\nEnter a document for classification: ")

labels = ["Technology", "Sports", "Politics", "Entertainment"]

classification_result = classifier(document, labels)

print("\nDocument Classification Result")
print("Predicted Category :", classification_result["labels"][0])
print("Confidence :", round(classification_result["scores"][0], 4))