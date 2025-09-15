import numpy as np
import cv2
import os


'''
Code to normalize numpy methods across machines
See https://github.com/Sentdex/nnfs/blob/master/nnfs/core.py for more information
'''


# Initializes NNFS
def np_init(dot_precision_workaround=True, default_dtype='float32', random_seed=0):

    # Numpy methods to be replaced for a workaround
    methods_to_enclose = [
        [np, 'zeros', False, 1],
        [np.random, 'randn', True, None],
        [np, 'eye', False, 1],
    ]

    # https://github.com/numpy/numpy/issues/15591
    # np.dot() is not consistent between machines
    # This workaround raises consistency
    # we make computations using float64, but return float32 data
    if dot_precision_workaround:
        orig_dot = np.dot
        def dot(*args, **kwargs):
            return orig_dot(*[a.astype('float64') for a in args], **kwargs).astype('float32')
        np.dot = dot
    else:
        methods_to_enclose.append([np, 'dot', True, None])

    # https://github.com/numpy/numpy/issues/6860
    # It is not possible to set default datatype with numpy
    # To make it able to enable and disable above workaround and set dtype
    # we'll enclose numpy method's with own one which will force different datatype
    if default_dtype:
        for method in methods_to_enclose:
            enclose(method, default_dtype)

    # Set seed to the given value (0 by default)
    if random_seed is not None:
        np.random.seed(random_seed)


# Encloses numpy method
def enclose(method, default_dtype):

    # Save a handler to original method
    method.append(getattr(*method[:2]))
    def enclosed_method(*args, **kwargs):

        # If flag is True - use .astype()
        if method[2]:
            return method[4](*args, **kwargs).astype(default_dtype)

        # Else pass dtype in kwargs
        else:
            if len(args) <= method[3] and 'dtype' not in kwargs:
                kwargs['dtype'] = default_dtype
            return method[4](*args, **kwargs)

    # Replace numpy method with enclosed one
    setattr(*method[:2], enclosed_method)


# Loads a MNIST dataset
def load_mnist_dataset(dataset, path):
    
    # Scan all the directories and create a list of labels
    labels = os.listdir(os.path.join(path, dataset))
    
    # Create lists for samples and labels
    X = []
    y = []
 
    # For each label folder
    for label in labels:
    
        # And for each image in given folder
        for file in os.listdir(os.path.join(path, dataset, label)):
        
            # Read the image
            image = cv2.imread(
            os.path.join(path, dataset, label, file),
            cv2.IMREAD_UNCHANGED)
            
            # And append it and a label to the lists
            X.append(image)
            y.append(label)
        
    # Convert the data to proper numpy arrays and return
    return np.array(X), np.array(y).astype('uint8')

# MNIST dataset (train + test)
def create_data_mnist(path):
    
    # Load both sets separately
    X, y = load_mnist_dataset('train', path)
    X_test, y_test = load_mnist_dataset('test', path)
    
    # And return all the data
    return X, y, X_test, y_test


def save_prompt(model, path):

    # ask the user if they want to save the model
    saving = input('Do you want to save the model (y/n): ').lower().strip()

    if saving == 'y':
        saveType = int(input('Do you want to do a shallow save (just the weights and biases)'
                            'or deep save (all the model attributes)? Enter 1 for shallow'
                            'or 2 for deep: '))
        
        name = input('What do you want to name the model: ').strip()
            
        if saveType == 1:
            params_file_path = os.path.join(path, name)  
            model.save_parameters(params_file_path)  
        elif saveType == 2:
            model_file_path = os.path.join(path, name)  
            model.save(model_file_path)  
        else:
            # prompt the user again
            print('Incorrect input, please try again.')
            save_prompt(model, path)  
    else:
        exit()


def create_directory():
     # Determine the directory where the current script is located
    script_directory = os.path.dirname(os.path.abspath(__file__))
        
    # Define the path for the "Models" folder within that directory
    models_directory = os.path.join(script_directory, "Models")
        
    # Check if the "Models" folder exists; if not, create it
    if not os.path.exists(models_directory):
        os.makedirs(models_directory)
        print(f'"Models" folder created at: {models_directory}')
    else:
        print(f'"Models" folder already exists at: {models_directory}')
    
    # return directory to "Models" folder
    return models_directory