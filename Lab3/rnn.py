from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,SimpleRNN, Dense
vocab_size = 10000
max_len =200
(x_train,y_train),(x_test,y_test) = imdb.load_data(num_words = vocab_size)
x_train = pad_sequences(x_train,maxlen = max_len)
x_test = pad_sequences(x_test,maxlen = max_len)
mymodel = Sequential([
    Embedding(vocab_size,128,input_length = max_len),
    SimpleRNN(64),
    Dense(1,activation = 'tanh')
])
mymodel.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = mymodel.fit(x_train, y_train, epochs=20, batch_size=64, validation_data=(x_test, y_test))
print(history)
mymodel.save('model.keras')
import numpy as np
from sklearn.metrics import classification_report

# Get raw predictions (probabilities)
y_pred_probs = model.predict(x_test)
# Convert probabilities to binary class (0 or 1)
y_pred = (y_pred_probs > 0.5).astype("int32")

# Print detailed stats
print(classification_report(y_test, y_pred))