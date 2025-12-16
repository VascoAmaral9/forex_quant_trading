import tensorflow as tf

#1360 samples
TrainingRange = 1100
TestingRange = 260
pos_trainingEnd = 25 #12:00
pos_target = 33 #16:30

LearningRate = 0.00001
Epochs = 200
Epochs2 = 15
BatchSize = 8
NeuronsHL1 = 22
NeuronsHL2 = 19
NeuronsHL3 = 0
NeuronsHL4 = 0
Activation = 'tanh'
Dropout = 0.2

#Define Loss and Optimizer
def sum_squared_error(y_true, y_pred):
    return tf.keras.backend.sum(tf.keras.backend.square(y_pred - y_true))
def root_mean_squared_error(y_true, y_pred):
    return tf.keras.backend.sqrt(tf.keras.backend.mean(tf.keras.backend.square(y_pred - y_true)))
opt = tf.keras.optimizers.Adam(learning_rate=LearningRate)