Œ&import numpy as np

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01, momentum=0.9):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.momentum = momentum

        # Initialize weights and biases
        # He initialization for hidden layer (assuming sigmoid/tanh, but He is good for ReLU too, Xavier is better for Sigmoid)
        # Using Xavier/Glorot initialization for Sigmoid
        limit_h = np.sqrt(6 / (input_size + hidden_size))
        self.W1 = np.random.uniform(-limit_h, limit_h, (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))

        limit_o = np.sqrt(6 / (hidden_size + output_size))
        self.W2 = np.random.uniform(-limit_o, limit_o, (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

        # Velocity for momentum
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500))) # Clip to avoid overflow

    def sigmoid_derivative(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, X):
        # Hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)

        # Output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2

    def backward(self, X, y_one_hot):
        m = X.shape[0]

        # Output layer error
        # dL/dz2 = a2 - y (for Cross Entropy Loss with Softmax)
        dz2 = self.a2 - y_one_hot
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        # Hidden layer error
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * self.sigmoid_derivative(self.z1)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        # Update weights with momentum
        self.vW2 = self.momentum * self.vW2 - self.learning_rate * dW2
        self.vb2 = self.momentum * self.vb2 - self.learning_rate * db2
        self.vW1 = self.momentum * self.vW1 - self.learning_rate * dW1
        self.vb1 = self.momentum * self.vb1 - self.learning_rate * db1

        self.W2 += self.vW2
        self.b2 += self.vb2
        self.W1 += self.vW1
        self.b1 += self.vb1

    def train(self, X, y, epochs=1000, patience=10, validation_data=None):
        n_classes = self.output_size
        y_one_hot = np.eye(n_classes)[y]
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        history = {'loss': [], 'val_loss': []}

        for epoch in range(epochs):
            # Forward pass
            self.forward(X)
            
            # Backward pass
            self.backward(X, y_one_hot)
            
            # Calculate loss (Cross Entropy)
            loss = -np.mean(np.sum(y_one_hot * np.log(self.a2 + 1e-9), axis=1))
            history['loss'].append(loss)

            if validation_data:
                X_val, y_val = validation_data
                y_val_one_hot = np.eye(n_classes)[y_val]
                val_probs = self.forward_val(X_val)
                val_loss = -np.mean(np.sum(y_val_one_hot * np.log(val_probs + 1e-9), axis=1))
                history['val_loss'].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best weights (simplified)
                    best_weights = (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch}")
                        self.W1, self.b1, self.W2, self.b2 = best_weights
                        break
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

        return history

    def forward_val(self, X):
        # Separate forward pass for validation to not overwrite training state (z1, a1, etc.)
        z1 = np.dot(X, self.W1) + self.b1
        a1 = self.sigmoid(z1)
        z2 = np.dot(a1, self.W2) + self.b2
        a2 = self.softmax(z2)
        return a2

    def predict(self, X):
        probs = self.forward_val(X)
        return np.argmax(probs, axis=1)
Œ& *cascade082,file:///c:/Users/dell/proj/neural_network.py