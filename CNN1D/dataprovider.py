import numpy as np
import os


sequence_length = 700
total_features = 57
sequence_profiles = 21
secstrucs_labels = 8
cnn_window = 17


def import_data(data_dir):
    ds = np.load(data_dir)
    ds = np.reshape(ds, (ds.shape[0], sequence_length, total_features))
    ret = np.zeros((ds.shape[0], ds.shape[1], sequence_profiles + secstrucs_labels))
    ret[:, :, 0:sequence_profiles] = ds[:, :, 35:56]
    ret[:, :, sequence_profiles:] = ds[:, :, sequence_profiles + 1:sequence_profiles+ 1 + secstrucs_labels]
    return ret


def split_data(Dataset, seed=None):
    
    if seed is not None:
        np.random.seed(seed)
        np.random.shuffle(Dataset)
    Train = Dataset[0:300, :, :]
    Test = Dataset[300:310, :, :]
    Validation = Dataset[310:, :, :]
    return Train, Test, Validation

def split_inputs_labels(D):
    X = D[:, :, 0:sequence_profiles]
    Y = D[:, :, sequence_profiles:sequence_profiles + secstrucs_labels]
    return X, Y

def reshape_inputs(X):
    margins = np.zeros((X.shape[0], X.shape[2], int(cnn_window/2)))
    Xswp = np.swapaxes(X, 1, 2)
    Xaugswp = np.dstack((margins, Xswp, margins))
    Xaug = np.swapaxes(Xaugswp, 1, 2)
    Xtmp = np.zeros((Xaug.shape[0], Xaug.shape[1] - cnn_window + 1, cnn_window, sequence_profiles))
    for i in range(Xaug.shape[1] - cnn_window + 1):
        Xtmp[:, i, :, :] = Xaug[:, i:i+cnn_window, :]
    Xnew = np.reshape(Xtmp, (Xaug.shape[0]*(Xaug.shape[1] - cnn_window + 1), cnn_window, sequence_profiles))
    return Xnew

def resphape_labels(Y):
    Ynew = np.reshape(Y, (Y.shape[0]*Y.shape[1], Y.shape[2]))
    return Ynew


def get_dataset(data_dir):

    D = import_data(data_dir)

    Train, Test, Validation = split_data(D)

    X_train, Y_train = split_inputs_labels(Train)
    X_test, Y_test = split_inputs_labels(Test)
    X_validation, Y_validation = split_inputs_labels(Validation)
    print('payman test:',X_train.shape, X_test.shape, Y_train.shape, X_validation.shape, Y_test.shape, Y_validation.shape)


    Xtrain = reshape_inputs(X_train)
    Xtest = reshape_inputs(X_test)
    Xvalidation = reshape_inputs(X_validation)
    
    Ytrain = resphape_labels(Y_train)
    Ytest = resphape_labels(Y_test)
    Yvalidation = resphape_labels(Y_validation)
    print('payman test:', Xtrain.shape, Xtest.shape, Xvalidation.shape, Ytrain.shape, Ytest.shape, Yvalidation.shape)

    return Xtrain, Xtest, Xvalidation, Ytrain, Ytest, Yvalidation

