# Protein's secondry structure prediction using sequence profiles
# Based on Princeton's CullPDB Datasets
# Payman Azaripasand

import numpy as np
import matplotlib.pyplot as plt
from dataprovider import get_dataset
import keras_models


## Note that inside dataprovider.py and in split_data(*) we should modify 
## the Train/Test/Validation split ratios accordingly!
data_dir = "data_red\\cullpdb+profile_6133_reduced_f.npy"

Xtrain, Xtest, Xvalidation, Ytrain, Ytest, Yvalidation = get_dataset(data_dir)


net = keras_models.CNN1D_model()

net_obj = None
BatchSize = 64 # 128
N_epochs = 1 # 20

net_obj = net.fit(Xtrain, Ytrain, epochs=N_epochs, batch_size=BatchSize, shuffle=True,
                        validation_data=(Xvalidation, Yvalidation), callbacks=[keras_models.callbks])

scores = net.evaluate(Xtest, Ytest)
print("Acc: " + str(scores[1]) + ", Loss: " + str(scores[0]) + ", MeanSqrErr: " + str(scores[2]) + ", MeanAbsErr: " + str(scores[3]))

pred = net.predict(Xtest[1].reshape(1, 17, 21))

plt.subplot(211)
plt.plot(net_obj.history['acc'])
plt.plot(net_obj.history['val_acc'])
plt.title('accuracy')
plt.ylabel('accuracy')
# plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.subplot(212)
plt.plot(net_obj.history['mean_squared_error'])
plt.plot(net_obj.history['val_mean_squared_error'])
plt.title('mean_squared_error')
plt.ylabel('mean_squared_error')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper right')
plt.show()
