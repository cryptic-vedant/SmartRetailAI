import random
import pandas as pd

positive = [
    "The product quality is excellent.",
    "Fast delivery and great service.",
    "Very satisfied with my purchase.",
    "The staff was very helpful.",
    "Amazing shopping experience.",
    "Packaging was perfect.",
    "Affordable prices and good quality.",
    "Highly recommend this store.",
    "The checkout process was smooth.",
    "Excellent customer support."
]

negative = [
    "The product arrived damaged.",
    "Very poor customer service.",
    "Delivery was delayed.",
    "The quality is terrible.",
    "I want a refund.",
    "The staff was rude.",
    "Packaging was broken.",
    "Not worth the money.",
    "Very disappointed.",
    "The app keeps crashing."
]

neutral = [
    "The product arrived today.",
    "I visited the store yesterday.",
    "The item is available.",
    "The package contains two products.",
    "The store opens at nine.",
    "The order has been shipped.",
    "Payment was completed.",
    "I purchased a blue shirt.",
    "The order number is 12345.",
    "Customer support replied."
]

rows = []

for _ in range(150):
    rows.append([random.choice(positive), "Positive"])

for _ in range(150):
    rows.append([random.choice(negative), "Negative"])

for _ in range(150):
    rows.append([random.choice(neutral), "Neutral"])

random.shuffle(rows)

df = pd.DataFrame(rows, columns=["text", "sentiment"])

df.to_csv(
    "app/data/sentiment/sentiment_dataset.csv",
    index=False
)

print("Dataset created!")
print(df.head())