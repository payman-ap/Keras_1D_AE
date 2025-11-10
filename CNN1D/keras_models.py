import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv1D, Dense, Dropout, MaxPooling1D, BatchNormalization, Flatten, UpSampling1D
from keras import callbacks, optimizers
import dataprovider


LearningRate = 1e-3
DrpOut = 0.33


Early_Stopping = callbacks.EarlyStopping(monitor='val_loss', min_delta=0, patience=1, verbose=0, mode='min', 
                                            baseline=None, restore_best_weights=True)
filepath="cullpdb+profile_6133_reduced_f_mdl.hdf5"
callbks = callbacks.ModelCheckpoint(filepath, monitor='val_acc', verbose=1, save_best_only=True, 
                                            save_weights_only=False, mode='max', period=1)


def CNN1D_model():
    mdl = Sequential()
    mdl.add(Conv1D(128, 5, padding='same', activation='relu', input_shape=(dataprovider.cnn_window, dataprovider.sequence_profiles)))
    mdl.add(BatchNormalization())
    mdl.add(MaxPooling1D(pool_size=2))
    mdl.add(Dropout(DrpOut))
    mdl.add(Conv1D(128, 3, padding='same', activation='relu'))
    mdl.add(BatchNormalization())
    mdl.add(MaxPooling1D(pool_size=2))
    mdl.add(Dropout(DrpOut))
    mdl.add(Conv1D(64, 3, padding='same', activation='relu'))
    mdl.add(BatchNormalization())
    mdl.add(MaxPooling1D(pool_size=2))
    mdl.add(Dropout(DrpOut))

    mdl.add(Flatten()) 
    mdl.add(Dense(128, activation='relu'))
    mdl.add(Dense(32, activation='relu'))
    mdl.add(Dense(dataprovider.secstrucs_labels, activation=tf.nn.softmax))
    opt = optimizers.Adam(lr=LearningRate)
    mdl.compile(optimizer=opt,
              loss='categorical_crossentropy',
              metrics=['accuracy', 'mse', 'mae'])
    

    mdl.summary()

    return mdl

