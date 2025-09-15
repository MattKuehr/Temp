import numpy as np

# Dense layer
class Layer_Dense:

    # Layer initialization
    def __init__(self, n_inputs, n_neurons, scaler = 0.01, init_method='random',
                weight_regularizer_l1=0, weight_regularizer_l2=0,
                bias_regularizer_l1=0, bias_regularizer_l2=0):

        # Random initialization (default)
        if init_method == 'random':
            self.weights = scaler * np.random.randn(n_inputs, n_neurons)
            self.biases = np.zeros((1, n_neurons))
        
        # Uniform distribution
        elif init_method == 'uniform':
            limit = 1 / np.sqrt(n_inputs)
            self.weights = scaler * np.random.uniform(-limit, limit, size=(n_inputs, n_neurons))
            self.biases = np.zeros((1, n_neurons))

        # Glorot initialization (uniform)   
        elif init_method == 'glorot':
            limit = np.sqrt(6 / (n_inputs + n_neurons))
            self.weights = scaler * np.random.uniform(-limit, limit, size=(n_inputs, n_neurons))
            self.biases = np.zeros((1, n_neurons))

        # He initialization (normal) (fan_in)
        elif init_method == 'he':
            # fan_in mode (there is also fan_out and fan_avg)
            std_dev = np.sqrt(2 / n_inputs)
            self.weights = scaler * np.random.normal(0, std_dev, size=(n_inputs, n_neurons))
            self.biases = np.zeros((1, n_neurons))
        
        # LeCun initialization (normal)
        elif init_method == 'lecun':
            std_dev = 1 / np.sqrt(n_inputs)
            self.weights = scaler * np.random.normal(0 , std_dev, size=(n_inputs, n_neurons))
            self.biases = np.zeros((1, n_neurons))

        else:
            bad_init = ("Invalid weight initialization selected, try: \n"
            "\'random\' \n"
            "\'uniform\' \n"
            "\'glorot\' \n"
            "\'he\' \n"
            "\'lecun\' \n"
            "Be cautious with your selection of \'scaler\' for these methods.")

            raise Exception(bad_init)
        
        # Set regularization strength
        self.weight_regularizer_l1 = weight_regularizer_l1
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.bias_regularizer_l2 = bias_regularizer_l2
    
    # Forward pass
    def forward(self, inputs, training):
        
        # Remember input values
        self.inputs = inputs
        
        # Calculate output values from inputs, weights and biases
        self.output = np.dot(inputs, self.weights) + self.biases

    # Backward pass
    def backward(self, dvalues):
        
        # Gradients on parameters
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)

        # Gradients on regularization
        # L1 on weights
        if self.weight_regularizer_l1 > 0:
            dL1 = np.ones_like(self.weights)
            dL1[self.weights < 0] = -1
            self.dweights += self.weight_regularizer_l1 * dL1
        
        # L2 on weights
        if self.weight_regularizer_l2 > 0:
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights
        
        # L1 on biases
        if self.bias_regularizer_l1 > 0:
            dL1 = np.ones_like(self.biases)
            dL1[self.biases < 0] = -1
            self.dbiases += self.bias_regularizer_l1 * dL1
        
        # L2 on biases
        if self.bias_regularizer_l2 > 0:
            self.dbiases += 2 * self.bias_regularizer_l2 * self.biases
        
        # Gradient on values
        self.dinputs = np.dot(dvalues, self.weights.T)

    # Retrieve layer parameters
    def get_parameters(self):
        return self.weights, self.biases

    # Set weights and biases in a layer instance
    def set_parameters(self, weights, biases):
        self.weights = weights
        self.biases = biases


# Dropout
class Layer_Dropout:
    
    # Init
    def __init__(self, rate):
        
        # Store rate, we invert it as for example for dropout
        # of 0.1 we need success rate of 0.9
        self.rate = 1 - rate
    
    # Forward pass
    def forward(self, inputs, training):
        
        # Save input values
        self.inputs = inputs
        
        # If not in the training mode - return values
        if not training:
            self.output = inputs.copy()
            return
    
        # Generate and save scaled mask
        self.binary_mask = np.random.binomial(1, self.rate,
        size=inputs.shape) / self.rate
        
        # Apply mask to output values
        self.output = inputs * self.binary_mask

    # Backward pass
    def backward(self, dvalues):
        
        # Gradient on values
        self.dinputs = dvalues * self.binary_mask


# Input "layer"
class Layer_Input:
    
    # Forward pass
    def forward(self, inputs, training):
        self.output = inputs