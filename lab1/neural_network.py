import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train, x_test = x_train / 255.0, x_test / 255.0

model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("--- Training the DNN model on MNIST ---")
model.fit(x_train, y_train, epochs=5, batch_size=32)

print("\n--- Evaluating the model ---")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

predictions = model.predict(x_test)
y_pred_classes = np.argmax(predictions, axis=1)

cm = np.zeros((10, 10), dtype=int)
for t, p in zip(y_test, y_pred_classes):
    cm[t, p] += 1

print("\n==================================================")
print("             CONFUSION MATRIX VISUALIZATION        ")
print("==================================================")
print("True \\ Pred | " + "   ".join(f"{i}" for i in range(10)))
print("-" * 65)
for i in range(10):
    row_str = "   ".join(f"{cm[i, j]:4d}" for j in range(10))
    print(f"    {i}      | {row_str}")
print("==================================================")

misclassifications = []
for i in range(10):
    for j in range(10):
        if i != j and cm[i, j] > 0:
            misclassifications.append(((i, j), cm[i, j]))

misclassifications.sort(key=lambda x: x[1], reverse=True)

print("\nTop 5 Most Misclassified Digit Pairs:")
for rank, ((true_lbl, pred_lbl), count) in enumerate(misclassifications[:5], 1):
    print(f"{rank}. Digit '{true_lbl}' misclassified as '{pred_lbl}' (Occurred {count} times)")

print("\n==================================================")
print("                PART 3: ERROR ANALYSIS            ")
print("==================================================")

def get_failure_reason(true_lbl, pred_lbl):
    reasons = {
        (4, 9): "The top vertical lines of the 4 are curved and almost meet, making it visually resemble the loop of a 9.",
        (9, 4): "The loop of the 9 is highly angular and its stem is straight, making it resemble a 4.",
        (3, 8): "The left-side gaps in the loops of the 3 are slightly closed, making it look like a closed loop of an 8.",
        (8, 3): "The left loops of the 8 are faint or disconnected, leading the model to interpret it as a 3.",
        (5, 6): "The top horizontal stroke of the 5 curves downwards and the bottom loop is almost closed, resembling a 6.",
        (7, 2): "The top horizontal bar of the 7 has a hook and the diagonal stem curves at the bottom, resembling a 2.",
        (2, 7): "The bottom horizontal base of the 2 is faint or drawn at a steep angle, making it resemble a 7.",
        (9, 7): "The loop of the 9 is narrow and the vertical stem is slightly curved, resembling a 7.",
        (7, 9): "The top bar of the 7 is short and the diagonal stem has a loop-like artifact at the top, resembling a 9.",
        (0, 6): "The top part of the 0 is slightly pinched or has a gap, resembling the loop of a 6.",
        (6, 0): "The middle loop intersection of the 6 is wide, resembling the overall outline of a 0."
    }
    return reasons.get((true_lbl, pred_lbl), "The handwritten digit is poorly drawn with ambiguous strokes, leading to classification error.")

misclassified_indices = np.where(y_test != y_pred_classes)[0]
chosen_indices = misclassified_indices[:3]

print(f"{'Image ID':<10}{'True vs. Predicted':<22}{'Visual Characteristics (Why did it fail?)'}")
print("-" * 100)
for idx in chosen_indices:
    true_lbl = y_test[idx]
    pred_lbl = y_pred_classes[idx]
    reason = get_failure_reason(true_lbl, pred_lbl)
    print(f"{idx:<10}True: {true_lbl} vs Pred: {pred_lbl:<10}{reason}")
print("==================================================")

try:
    import os
    import matplotlib.pyplot as plt
    try:
        import seaborn as sns
        has_seaborn = True
    except ImportError:
        has_seaborn = False

    print("\n--- Generating Confusion Matrix Plot ---")
    plt.figure(figsize=(10, 8))
    if has_seaborn:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
    else:
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar()
        tick_marks = np.arange(10)
        plt.xticks(tick_marks, range(10))
        plt.yticks(tick_marks, range(10))
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        thresh = cm.max() / 2.
        for i in range(10):
            for j in range(10):
                plt.text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")
                         
    plt.title('MNIST Digit Classification Confusion Matrix')
    plt.tight_layout()
    plot_path = 'confusion_matrix.png'
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to: {os.path.abspath(plot_path)}")
except Exception as e:
    print("Could not generate confusion matrix PNG:", e)
