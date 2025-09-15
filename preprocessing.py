from typing import Tuple, List
import numpy as np
import math

# Custom CSV reader
class CustomCSVReader:
    def __init__(self, filepath, delimiter=","):
        self.filepath = filepath
        self.delimiter = delimiter
        self.data, self.column_names = self._read_file()

    def _read_file(self):
        # Open and read the file
        with open(self.filepath, "r") as f:
            # Read the first line for column names
            column_names = f.readline().strip().split(self.delimiter)
            
            # Read the remaining lines as data
            data = []
            for line in f:
                values = line.strip().split(self.delimiter)
                data.append(values)
                
        # Convert data to numpy array for easier processing
        data = np.array(data)  # Assuming numeric data; adjust dtype as needed
        return data, column_names

    def get_output(self, column_name, flatten=True):
        # Find the index of the column name
        if column_name not in self.column_names:
            raise ValueError(f"Column '{column_name}' not found in CSV.")
        col_idx = self.column_names.index(column_name)
        
        if flatten==True: # For classification
            # Return the specified column as a 1D array
            return self.data[:, col_idx]
        
        if flatten==False: # For regression
            return np.array([[row[col_idx]] for row in self.data])

    def get_inputs(self, column_names: List[str], dtype: str = 'float64'):
        
        # Check if all column names are valid
        col_indices = [self.column_names.index(name) for name in column_names if name in self.column_names]
        
        if len(col_indices) != len(column_names):
            missing = set(column_names) - set(self.column_names)
            raise ValueError(f"Columns {missing} not found in CSV.")
        
        # Return the specified columns as a 2D array
        return self.data[:, col_indices].astype('float64')
    
# From-scratch Train-Test-Split
def custom_train_test_split(X, y, test_size=0.25, random_state=None):
    '''
    To add:
    -Shuffle condition 
    -Stratify behavior
    -Type hints for numpy arrays
    '''

    # Check if X and y have the same number of samples
    if len(X) != len(y):
        raise ValueError("Features and labels must have the same number of samples")
    
    # Set random seed for reproducibility if random_state is provided
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate a randomized array of indices
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    
    # Calculate the split index based on test_size
    split_idx = int(len(X) * (1 - test_size))
    
    # Split indices for training and testing sets
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    # Split the data
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test

def full_tts(
        X: np.ndarray, y: np.ndarray,
        train_frac: float, val_frac: float,
        test_frac: float, shuffle: bool = True,
        random_state: int = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: 
    
    if not abs(train_frac + val_frac + test_frac - 1) < 1e-6:
        raise ValueError('Sum of splits must equal 1.0.')
    
    if len(X) != len(y):
        raise TypeError('X and y arrays must be of same length')

    if shuffle:
        if random_state:
            np.random.seed(random_state)
        indices = np.arange(len(X))
        np.random.shuffle(indices)

    train_idx = math.floor(train_frac * len(X))
    val_idx = math.floor(val_frac * len(X)) + train_idx

    train_indices = indices[:train_idx]
    val_indices = indices[train_idx : val_idx]
    test_indices = indices[val_idx:]

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    return X_train, y_train, X_val, y_val, X_test, y_test



# data normalization function
def normalize(X_train, X_test, X_val=None):
    # Extracting max, min and range from training data 
    # to use for normalization
    X_train_max = np.max(X_train, axis=0)
    X_train_min = np.min(X_train, axis=0)
    train_range = X_train_max - X_train_min

    # Guard against zero-range features to avoid division by zero
    # If a feature has constant value, keep it at 0 after centering
    safe_range = np.where(train_range == 0, 1, train_range)

    # Normalizing training, validation and testing data
    X_train = 2 * ((X_train - X_train_min) / safe_range) - 1
    X_test = 2 * ((X_test - X_train_min) / safe_range) - 1

    # Normalizing validation data if it exists
    if X_val is not None:
        X_val = 2 * ((X_val - X_train_min) / safe_range) - 1
    else:
        X_val = None
    
    return X_train, X_test, X_val


# Simple scaler for regression targets (y)
class TargetStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, y: np.ndarray):
        # y expected shape (n_samples, 1)
        self.mean_ = np.mean(y, axis=0)
        self.std_ = np.std(y, axis=0)
        # Avoid division by zero
        self.std_ = np.where(self.std_ == 0, 1, self.std_)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean_) / self.std_

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * self.std_ + self.mean_
