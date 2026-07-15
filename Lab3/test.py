import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# 1. Load the model and the word index
model = load_model('model.keras')
word_index = imdb.get_word_index()

# 2. Define the preprocessing and prediction function
def predict_sentiment(text, model, maxlen=200):
    # Standardize: lowercase and split
    words = text.lower().split()
    
    # Convert words to integers (mapping words to the IMDb training vocabulary)
    # The +3 offset is necessary because 0, 1, and 2 are reserved by Keras
    sequence = [word_index.get(word, 2) + 3 for word in words]
    
    # Pad or truncate to exactly 200 (the input shape the RNN expects)
    padded_sequence = pad_sequences([sequence], maxlen=maxlen)
    
    # Predict
    # Result is a probability between 0 and 1
    prediction = model.predict(padded_sequence, verbose=0)
    score = prediction[0][0]
    
    sentiment = "Positive" if score > 0.5 else "Negative"
    return sentiment, score

# 3. Test with custom cases
test_cases = [
    "This movie was absolutely brilliant and I loved every minute of it",
    "A total waste of time, the plot was boring and the acting was terrible",
    "It was an okay movie, not the best but certainly not the worst"
]

for case in test_cases:
    sentiment, score = predict_sentiment(case, model)
    print(f"Text: {case[:50]}... \nResult: {sentiment} (Score: {score:.4f})\n")