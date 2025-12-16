import importlib
import pandas as pd
import numpy as np
np.set_printoptions(threshold=np.inf)
import tensorflow as tf
#Tunning Constants
import HyperParameters_12 as HP
importlib.reload(HP)

#Read Dataframe with training and test values
vector_IWMA = pd.read_csv('Data\EURUSD\Vectors30MIN\IWMA_12.csv', index_col=0)
vector_prices = pd.read_csv('Data\EURUSD\Vectors30MIN\prices_12.csv', index_col=0)

#Ranges of train and test data
train_range = vector_IWMA.columns.tolist()[:HP.TrainingRange]
test_range = vector_IWMA.columns.tolist()[HP.TrainingRange:]
time_range = vector_IWMA.index.tolist()[0:HP.pos_trainingEnd]

vectorX = vector_IWMA[0:HP.pos_trainingEnd].copy()
vectorY = vector_IWMA[HP.pos_target:].copy()

vectorX_train = vectorX[train_range].copy().transpose()
vectorY_train = vectorY[train_range].copy().transpose()

vectorX_test = vectorX[test_range].copy().transpose()
vectorY_test = vectorY[test_range].copy().transpose()

#Train and Test Datasets for TensorFlow
train_dataset = (
    tf.data.Dataset.from_tensor_slices(
        (
            tf.cast(vectorX_train.values, tf.float32),
            tf.cast(vectorY_train.values, tf.float32)
        )
    )
)
test_dataset = (
    tf.data.Dataset.from_tensor_slices(
        (
            tf.cast(vectorX_test.values, tf.float32),
            tf.cast(vectorY_test.values, tf.float32)
        )
    )
)

train_dataset = train_dataset.shuffle(len(vectorX_train))
train_dataset = train_dataset.repeat(HP.Epochs)
train_dataset = train_dataset.batch(HP.BatchSize)
test_dataset = test_dataset.batch(1)

#Construction of ANN model
ANNmodel = tf.keras.models.Sequential()
ANNmodel2 = tf.keras.models.Sequential()
ANNmodel3 = tf.keras.models.Sequential()
#Input Layer
ANNmodel.add(tf.keras.layers.InputLayer(input_shape=(HP.pos_trainingEnd,)))
ANNmodel2.add(tf.keras.layers.InputLayer(input_shape=(HP.pos_trainingEnd,)))
ANNmodel3.add(tf.keras.layers.InputLayer(input_shape=(HP.pos_trainingEnd,)))
#Hidden Layers
ANNmodel.add(tf.keras.layers.Dense(units = HP.NeuronsHL1, activation = HP.Activation))
ANNmodel.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel.add(tf.keras.layers.Dense(units = HP.NeuronsHL2, activation = HP.Activation))
# ANNmodel.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel.add(tf.keras.layers.Dense(units = HP.NeuronsHL3, activation = HP.Activation))
# ANNmodel.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel.add(tf.keras.layers.Dense(units = HP.NeuronsHL4, activation = HP.Activation))
# ANNmodel.add(tf.keras.layers.Dropout(HP.Dropout))

ANNmodel2.add(tf.keras.layers.Dense(units = HP.NeuronsHL1, activation = HP.Activation))
ANNmodel2.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel2.add(tf.keras.layers.Dense(units = HP.NeuronsHL2, activation = HP.Activation))
# ANNmodel2.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel2.add(tf.keras.layers.Dense(units = HP.NeuronsHL3, activation = HP.Activation))
# ANNmodel2.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel2.add(tf.keras.layers.Dense(units = HP.NeuronsHL4, activation = HP.Activation))
# ANNmodel2.add(tf.keras.layers.Dropout(HP.Dropout))

ANNmodel3.add(tf.keras.layers.Dense(units = HP.NeuronsHL1, activation = HP.Activation))
ANNmodel3.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel3.add(tf.keras.layers.Dense(units = HP.NeuronsHL2, activation = HP.Activation))
# ANNmodel3.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel3.add(tf.keras.layers.Dense(units = HP.NeuronsHL3, activation = HP.Activation))
# ANNmodel3.add(tf.keras.layers.Dropout(HP.Dropout))
# ANNmodel3.add(tf.keras.layers.Dense(units = HP.NeuronsHL4, activation = HP.Activation))
# ANNmodel3.add(tf.keras.layers.Dropout(HP.Dropout))

#Output Layer
ANNmodel.add(tf.keras.layers.Dense(units = 1, activation = HP.Activation))
ANNmodel2.add(tf.keras.layers.Dense(units = 1, activation = HP.Activation))
ANNmodel3.add(tf.keras.layers.Dense(units = 1, activation = HP.Activation))

#Compiling - Loss and Optimizer
ANNmodel.compile(optimizer = HP.opt, loss = HP.sum_squared_error, metrics = HP.root_mean_squared_error)
ANNmodel2.compile(optimizer = HP.opt, loss = HP.sum_squared_error, metrics = HP.root_mean_squared_error)
ANNmodel3.compile(optimizer = HP.opt, loss = HP.sum_squared_error, metrics = HP.root_mean_squared_error)
#Training the model
ANNmodel.fit(train_dataset, epochs = HP.Epochs2)
ANNmodel.summary()
# ANNmodel2.fit(train_dataset, epochs = HP.Epochs2)
# ANNmodel2.summary()
# ANNmodel3.fit(train_dataset, epochs = HP.Epochs2)
# ANNmodel3.summary()
print("Learning Rate: %f" % HP.LearningRate)
print("Dropout Rate: %f" % HP.Dropout)
#Evaluate model
ANNmodel.evaluate(test_dataset)
# ANNmodel2.evaluate(test_dataset)
# ANNmodel3.evaluate(test_dataset)
#Save model
ANNmodel.save('Models/ANNmodel_12')
# ANNmodel2.save('Models/ANNmodel2_12')
# ANNmodel3.save('Models/ANNmodel3_12')
#











#######################
## OLD OLD OLD ##
#######################

# features = np.array(vectorX_test.values)
# target = np.array(vectorY_test.values.tolist())
# target = np.concatenate(target).ravel()
# initial = np.array(vectorI_test.values.tolist())
# initial = np.concatenate(initial).ravel()
# price1 = np.array(priceI_test.values.tolist())
# price1 = np.concatenate(price1).ravel()
# price2 = np.array(priceF_test.values.tolist())
# price2 = np.concatenate(price2).ravel()
#
# prediction = ANNmodel.predict(features).reshape(-1, )
#
# # real = target - initial
# # pred = prediction - initial
# # diff = real - pred
# accuracyIWMA = np.empty([len(target)])
# accuracyTRADE = np.empty([len(target)])
# accuracyTRADE2 = np.empty([len(target)])
# balance_pips = 0
# balance_pips2 = 0
# standby = 0
# for index, value in enumerate(initial):
#     #IWMA Accuracy
#     if target[index] > value and prediction[index] > value:
#         accuracyIWMA[index] = 1
#     elif target[index] < value and prediction[index] < value:
#         accuracyIWMA[index] = 1
#     else:
#         accuracyIWMA[index] = 0
#
#     #Trade Accuracy
#     if price2[index] > price1[index] and prediction[index] > value:
#         accuracyTRADE[index] = 1
#     elif price2[index] < price1[index] and prediction[index] < value:
#         accuracyTRADE[index] = 1
#     else:
#         print("Index: %d" % index)
#         print("Price1: %f " % price1[index] )
#         print("Price2: %f " % price2[index] )
#         print("IWMA1: %f " % initial[index] )
#         print("IWMA2: %f " % target[index] )
#         print("IWMA2P: %f " % prediction[index] )
#         print("\n")
#         accuracyTRADE[index] = 0
#
#     #NEW TRY
#     #Trade Accuracy2
#     if prediction[index] > value:
#         profit = price2[index] - price1[index]
#         if prediction[index] > 0:
#             profit2 = price2[index] - price1[index]
#             if profit2 > 0:
#                 accuracyTRADE2[index] = 1
#             else:
#                 accuracyTRADE2[index] = 0
#         else:
#             accuracyTRADE2[index] = 0
#             profit2 = 0
#             standby += 1
#             print("IndexSTAND: %d" % index)
#             print("Price1: %f " % price1[index])
#             print("Price2: %f " % price2[index])
#             print("IWMA1: %f " % initial[index])
#             print("IWMA2: %f " % target[index])
#             print("IWMA2P: %f " % prediction[index])
#             print("\n")
#     elif prediction[index] < value:
#         profit = price1[index] - price2[index]
#         if prediction[index] < 0:
#             profit2 = price1[index] - price2[index]
#             if profit2 > 0:
#                 accuracyTRADE2[index] = 1
#             else:
#                 accuracyTRADE2[index] = 0
#         else:
#             accuracyTRADE2[index] = 0
#             profit2 = 0
#             standby += 1
#             print("IndexSTAND: %d" % index)
#             print("Price1: %f " % price1[index])
#             print("Price2: %f " % price2[index])
#             print("IWMA1: %f " % initial[index])
#             print("IWMA2: %f " % target[index])
#             print("IWMA2P: %f " % prediction[index])
#             print("\n")
#     else:
#         profit = 0
#         profit2 = 0
#     balance_pips += profit
#     balance_pips2 += profit2
#
#
#
#     # if price2[index] > price1[index] and target[index] > value and value > 0:
#     #     accuracyTRADE2[index] = 1
#     # elif price2[index] < price1[index] and target[index] < value and value < 0:
#     #     accuracyTRADE2[index] = 1
#     # elif price2[index] > price1[index] and target[index] > value and value < 0:
#     #     accuracyTRADE2[index] = 0
#     #     standby += 1
#     #     print("IndexSTAND: %d" % index)
#     #     print("Price1: %f " % price1[index])
#     #     print("Price2: %f " % price2[index])
#     #     print("IWMA1: %f " % initial[index])
#     #     print("IWMA2: %f " % target[index])
#     #     print("\n")
#     # elif price2[index] < price1[index] and target[index] < value and value > 0:
#     #     accuracyTRADE2[index] = 0
#     #     standby += 1
#     #     print("IndexSTAND: %d" % index)
#     #     print("Price1: %f " % price1[index])
#     #     print("Price2: %f " % price2[index])
#     #     print("IWMA1: %f " % initial[index])
#     #     print("IWMA2: %f " % target[index])
#     #     print("\n")
#     # else:
#     #     accuracyTRADE2[index] = 0
#
#     # if accuracyIWMA[index] != accuracyTRADE[index]:
#     #     print("Index: %d" % index)
#     #     print("Price1: %f " % price1[index] )
#     #     print("Price2: %f " % price2[index] )
#     #     print("IWMA1: %f " % initial[index] )
#     #     print("IWMA2: %f " % target[index] )
#     #     print("\n")
#     #Pips made
#     # if target[index] > value:
#     #     profit = price2[index] - price1[index]
#     #     if value > 0:
#     #         profit2 = price2[index] - price1[index]
#     #     else:
#     #         profit2 = 0
#     # elif target[index] < value:
#     #     profit = price1[index] - price2[index]
#     #     if value < 0:
#     #         profit2 = price1[index] - price2[index]
#     #     else:
#     #         profit2 = 0
#     # else:
#     #     profit = 0
#     #     profit2 = 0
#     # balance_pips += profit
#     # balance_pips2 += profit2
#
# import plotly
# import plotly.graph_objs as go
# from plotly.offline import iplot
# plotly.offline.init_notebook_mode()
#
# trace1 = go.Scatter(x=vectorY_test.index,y=prediction,name = 'Prediction')
# trace2 = go.Scatter(x=vectorY_test.index,y=target,name = 'Target')
# trace3 = go.Scatter(x=vectorY_test.index,y=initial, name = 'Price at Decision')
# trace4 = go.Scatter(x=vectorY_test.index,y=price1, name = 'Price at 13:30')
# trace5 = go.Scatter(x=vectorY_test.index,y=price2, name = 'Price at 19:30')
#
# # day1 = go.Scatter(x=vector_prices.index,y=vector_prices['2017-12-07'],name = '7Dez17')
# # iwma1 = go.Scatter(x=vector_prices.index,y=vector_IWMA['2017-12-07'],name = '7Dez17')
#
# layout = go.Layout(
#     title='EURUSD',
#     xaxis=dict(title='Time'),
#     yaxis=dict(title='Price')
# )
#
# fig1 = dict(data=[trace1, trace2, trace3], layout=layout)
# fig2 = dict(data=[trace4, trace5], layout=layout)
# # fig3 = dict(data=[day1], layout=layout)
# # fig4 = dict(data=[iwma1], layout=layout)
# iplot(fig1)
# iplot(fig2)
# #iplot(fig3)
# #iplot(fig4)
# print("Accuracy IWMA: %f" % np.mean(accuracyIWMA))
# print("Accuracy TRADE: %f" % np.mean(accuracyTRADE))
# print("np sum1: %f" % np.sum(accuracyTRADE))
# print("np sum2: %f" % np.sum(accuracyTRADE2))
# accuracyTRADE2F = np.sum(accuracyTRADE2)/(len(accuracyTRADE2)-standby)
# print("Accuracy TRADE2: %f" % accuracyTRADE2F)
# print("Standby: %d" % standby)
# print("Balance in pips: %f" % balance_pips)
# print("Balance in pips2: %f" % balance_pips2)