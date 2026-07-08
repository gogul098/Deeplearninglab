import tensorflow as tf 
def generate_model():
    model = tf.keras.Sequential(
        [
        tf.keras.layers.Conv2D(32,kernel_size=3,activation='relu'),
        tf.keras.layers.MaxPool2D(pool_size=2,strides=2),
        tf.keras.layers.Conv2D(64,kernel_size=3,activation='relu'),
        tf.keras.layers.MaxPool2D(pool_size=2,strides=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1024,activation='relu'),
        tf.keras.layers.Dense(10,activation='softmax')
        ]
    )
    return model
(x_train,y_train),(x_test,y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train/255.0
x_test = x_test/255.0
x_train = x_train.reshape(-1,28,28,1)
x_test = x_test.reshape(-1,28,28,1)
my_cnn_model =  generate_model()
my_cnn_model.summary()
my_cnn_model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
final = my_cnn_model.fit(x=x_train,y=y_train,batch_size=32,epochs=5,validation_split = 0.1)
my_cnn_model.save("mnist_model.keras")
loaded_model = tf.keras.models.load_model('mnist_model.keras')
loss, accuracy = loaded_model.evaluate(x_test, y_test, verbose=2)
print(f"Loaded Model Accuracy: {accuracy * 100:.2f}%")
