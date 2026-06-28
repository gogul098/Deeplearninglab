import numpy as np

def step_activation(linear_output):
    return 1 if linear_output >= 0 else 0

def predict(x, weights, bias):
    linear_output = np.dot(x, weights) + bias
    return step_activation(linear_output)

def train_perceptron(X, y, lr=0.1, epochs=10):
    weights = np.zeros(X.shape[1])
    bias = 0.0
    
    print("--- Start Perceptron Training ---")
    for epoch in range(epochs):
        for i in range(len(X)):
            linear_output = np.dot(X[i], weights) + bias
            y_pred = step_activation(linear_output)
            update = lr * (y[i] - y_pred)
            weights += update * X[i]
            bias += update
            
        print(f"Epoch {epoch+1:02d}: Weights = {weights}, Bias = {bias:.2f}")
        
    print("--- Training Completed ---\n")
    return weights, bias

if __name__ == "__main__":
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y = np.array([0, 0, 0, 1])
    
    weights, bias = train_perceptron(X, y, lr=0.1, epochs=10)
    
    print("==================================================")
    print("                OUTPUT ANALYSIS                   ")
    print("==================================================")
    print("Dataset Used (AND/OR): AND")
    print(f"Final Weights (w1, w2): w1 = {weights[0]:.1f}, w2 = {weights[1]:.1f}")
    print(f"Final Bias (b)       : {bias:.2f}")
    print(f"Decision Boundary    : {weights[0]:.2f}x1 + {weights[1]:.2f}x2 + ({bias:.2f}) = 0")
    print("==================================================")
    
    print("\nVerification on Training Data:")
    for inputs in X:
        prediction = predict(inputs, weights, bias)
        print(f"Inputs: {inputs} -> Predicted: {prediction} (Expected: {1 if inputs[0] and inputs[1] else 0})")
