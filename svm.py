import importlib
import pandas as pd
import numpy as np
#np.set_printoptions(threshold=np.inf)
import sklearn as sl
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold
#Tunning Constants
import HyperParameters_SVM as HP
importlib.reload(HP)

#Read Dataframe with training and test values
price_sequences = pd.read_csv('Data\EURUSD\VectorsSVM\prices_zones.csv', index_col=0)

#Ranges of train and test data
price_range = price_sequences.columns.tolist()[:HP.pos_target]

vectorX = price_sequences[price_range].copy()
vectorX = vectorX.iloc[:,::-1]
vectorY = price_sequences['Zone'].copy()
X_train = vectorX[:HP.TrainingRange]
y_train = vectorY[:HP.TrainingRange]
X_test = vectorX[HP.TrainingRange:]
y_test = vectorY[HP.TrainingRange:]

X_train = np.array(X_train.values)
y_train = np.array(y_train.values)
X_test = np.array(X_test.values)
y_test = np.array(y_test.values)

# Set the parameters by cross-validation
tuned_parameters = [{'kernel': ['rbf'], 'gamma': [1e-1,1e-2,1e-3, 1e-4],
                      'C': [1, 10]}]
                     #{'kernel': ['poly'], 'gamma': [1e-1,1e-2,1e-3, 1e-4],
                    # 'C': [1, 10, 100, 1000], 'degree': [2,3]}]
                    #{'kernel': ['linear'], 'C': [1, 10, 100, 1000]}]

scores = ['accuracy', 'precision_macro', 'recall_macro']

# for score in scores:
#     print("# Tuning hyper-parameters for %s" % score)
#     print()
#
#     clf = GridSearchCV(
#         SVC(), tuned_parameters, scoring='%s' % score
#     )
#     clf.fit(X_train, y_train)
#
#     print("Best parameters set found on development set:")
#     print()
#     print(clf.best_params_)
#     print()
#     print("Grid scores on development set:")
#     print()
#     means = clf.cv_results_['mean_test_score']
#     stds = clf.cv_results_['std_test_score']
#     for mean, std, params in zip(means, stds, clf.cv_results_['params']):
#         print("%0.3f (+/-%0.03f) for %r"
#               % (mean, std * 2, params))
#     print()
#
#     print("Detailed classification report:")
#     print()
#     print("The model is trained on the full development set.")
#     print("The scores are computed on the full evaluation set.")
#     print()
#     y_true, y_pred = y_test, clf.predict(X_test)
#     print(confusion_matrix(y_true,y_pred))
#     print(classification_report(y_true, y_pred))
#     print()



SVMmodel = SVC(kernel=HP.kernel, gamma=HP.gamma, C=HP.C, degree=HP.n)

SVMmodel.fit(X_train, y_train)

y_pred_train = SVMmodel.predict(X_train)
y_pred = SVMmodel.predict(X_test)

print('\n')
print('#########################################')
print("Kernel:",HP.kernel)
print("Gamma:",HP.gamma)
print("C:",HP.C)
print("n:",HP.n)
print('#########################################')
print("\nTrain:\n")
print(confusion_matrix(y_train,y_pred_train))
print(classification_report(y_train,y_pred_train))
print("\nTest:\n")
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
print('\n')

# KFold Cross Validation approach
kf = KFold(n_splits=5, shuffle=False)
kf.split(vectorX)

# Initialize the accuracy of the models to blank list. The accuracy of each model will be appended to this list
accuracy_model = []

# Iterate over each train-test split
for train_index, test_index in kf.split(vectorX):
    # Split train-test
    X_train, X_test = vectorX.iloc[train_index], vectorX.iloc[test_index]
    y_train, y_test = vectorY[train_index], vectorY[test_index]
    # Train the model
    model = SVMmodel.fit(X_train, y_train)
    # Append to accuracy_model the accuracy of the model
    accuracy_model.append(accuracy_score(y_test, model.predict(X_test), normalize=True) * 100)

# Print the accuracy
print(accuracy_model)