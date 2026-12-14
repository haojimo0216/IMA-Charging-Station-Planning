import numpy as np

def sigmoid(x):
    # Clip to avoid overflow
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

class KLM_FNN:
    """
    Knowledge Library Model based on Feedforward Neural Network (FNN).
    Architecture (from TEVC 2025): D -> 16 (Sigmoid) -> 16 (Sigmoid) -> D (Linear)
    """
    def __init__(self, input_dim, learning_rate=0.01):
        self.D = input_dim
        self.lr = learning_rate
        
        # Initialize weights (He initialization for sigmoid/linear)
        self.W1 = np.random.randn(self.D, 16) * np.sqrt(2.0 / self.D)
        self.b1 = np.zeros(16)
        
        self.W2 = np.random.randn(16, 16) * np.sqrt(2.0 / 16)
        self.b2 = np.zeros(16)
        
        self.W3 = np.random.randn(16, self.D) * np.sqrt(2.0 / 16)
        self.b3 = np.zeros(self.D)

    def forward(self, X):
        """
        Forward propagation.
        X shape: (Batch, D) or (D,)
        """
        is_single = False
        if X.ndim == 1:
            X = X.reshape(1, -1)
            is_single = True
            
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = sigmoid(self.Z1)
        
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2)
        
        self.Z3 = np.dot(self.A2, self.W3) + self.b3
        self.A3 = self.Z3  # Linear activation for output
        
        if is_single:
            return self.A3[0]
        return self.A3

    def learningKnowledge(self, Q, epochs=10):
        """
        Train the FNN using collected experiences.
        Q is a list of tuples: (position, successful_direction)
        """
        if not Q:
            return
            
        # Convert Q to numpy arrays
        X_train = np.array([q[0] for q in Q])
        Y_train = np.array([q[1] for q in Q])
        
        m = X_train.shape[0]
        
        for _ in range(epochs):
            # Forward pass
            A3 = self.forward(X_train)
            
            # Compute gradients (MSE Loss: L = 1/m * sum((A3 - Y)^2))
            # dL/dA3 = 2/m * (A3 - Y)
            dZ3 = 2.0 / m * (A3 - Y_train)
            
            dW3 = np.dot(self.A2.T, dZ3)
            db3 = np.sum(dZ3, axis=0)
            
            dA2 = np.dot(dZ3, self.W3.T)
            dZ2 = dA2 * self.A1 * (1 - self.A1)  # Sigmoid derivative
            
            dW2 = np.dot(self.A1.T, dZ2)
            db2 = np.sum(dZ2, axis=0)
            
            dA1 = np.dot(dZ2, self.W2.T)
            # dZ1 = dA1 * sigmoid'(Z1) = dA1 * A1 * (1 - A1)
            dZ1 = dA1 * self.A1 * (1 - self.A1)
            
            dW1 = np.dot(X_train.T, dZ1)
            db1 = np.sum(dZ1, axis=0)
            
            # Update parameters
            self.W3 -= self.lr * dW3
            self.b3 -= self.lr * db3
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

    def utilizeKnowledge(self, x):
        """
        Predict the best evolutionary direction for position x.
        """
        return self.forward(x)
