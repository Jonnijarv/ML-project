# Machine Learning Project
# A SVM model with a linear kernel to predict traffic congestion near Otaniemi
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix, roc_curve, roc_auc_score, log_loss, auc, hinge_loss
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
from itertools import combinations
# Reading our data
df = pd.read_csv("keskinopeus_h_2018-01-01-2023-08-31.csv", nrows = 20000)
# Extracting the average speeds and traffic amounts respectively
X = df[["keskinopeus_kaikki","kaikki"]]
# We label the data according to the thresholds
# Heavily congested: 20%, Moderately congested: 30%, Not congested: 50%
low_speed = df["keskinopeus_kaikki"].quantile(0.2)
moderate_speed = df["keskinopeus_kaikki"].quantile(0.5)
heavy_cars = df["kaikki"].quantile(0.8)
moderate_cars = df["kaikki"].quantile(0.5)
# We implement a labelling function
def label_data(row):
    if row["keskinopeus_kaikki"] <= low_speed and row["kaikki"] >= heavy_cars:
        return 2 # Heavy congestion
    elif row["keskinopeus_kaikki"] <= moderate_speed and row["kaikki"] >=moderate_cars:
        return 1 # Moderate congestion
    else:
        return 0 # No congestion
# Now we may label the data accordingly
y = df.apply(label_data, axis = 1)
# Splitting our data into test, training and validation sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size = 0.3,random_state = 1)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size =0.5, random_state = 1)
# Logistic regression mode (classification)
logistic_model = LogisticRegression(random_state = 1, multi_class ='multinomial', solver='lbfgs')
logistic_model.fit(X_train,y_train)
y_train_pred = logistic_model.predict(X_train)
y_val_pred = logistic_model.predict(X_val)
y_test_pred = logistic_model.predict(X_test)
y_val_prob = logistic_model.predict_proba(X_val)
# Binarize the labels (one-vs-rest approach)
y_val_bin = label_binarize(y_val, classes=[0, 1, 2])
# Initialize an empty dictionary to store ROC curve data for each class
roc_data = {}
# Define class labels
class_labels = ['Not Congested', 'Moderately Congested', 'Heavily Congested']
# Compute ROC curve and ROC AUC score for each class
for i in range(len(class_labels)):
    fpr, tpr, _ = roc_curve(y_val_bin[:, i], y_val_prob[:, i])
    roc_auc = auc(fpr, tpr)
    roc_data[i] = {'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc}
# Plot ROC curves for each class
"""
plt.figure(figsize=(8, 6))
for i in range(len(class_labels)):
plt.plot(roc_data[i]['fpr'], roc_data[i]['tpr'], lw=2, label=f'ROC curve({class_labels[i]}) (AUC = {roc_data[i]["roc_auc"]:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])

plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for logistic regression')
plt.legend(loc='lower right')
plt.savefig("log_ROC.png")
plt.show()
"""
val_confusion_matrix = confusion_matrix(y_val, y_val_pred)
# Create a heatmap for the confusion matrix
"""
plt.figure(figsize=(8, 6))
sns.heatmap(val_confusion_matrix, annot=True, fmt='d', cmap='Blues',
xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig("log_matrix.png")
plt.show()
"""
# Compute accuracy scores
accuracy_score_log = accuracy_score(y_val, y_val_pred)
training_accuracy_log = accuracy_score(y_train, y_train_pred)
# Calculate log loss for the training set
training_log_loss = log_loss(y_train, logistic_model.predict_proba(X_train),labels=[0, 1, 2])
test_log_loss = log_loss(y_test, logistic_model.predict_proba(X_test),labels=[0, 1, 2])
# Initializing the SVM model with the linear kernel. The linear kernel uses thehinge loss function by default
svm = SVC(kernel = 'linear', probability=True, decision_function_shape='ovo')
# Training the model based on training data
svm.fit(X_train, y_train)
SVC(decision_function_shape='ovo', kernel='linear', probability=True)
# We can make predictions for the performance of our model and calculate theaccuracy
y_val_pred = svm.predict(X_val)
y_train_pred = svm.predict(X_train)
# The ROC requires class probabilites
y_val_prob = svm.predict_proba(X_val)

y_test_prob = svm.predict_proba(X_test)
y_val_bin = label_binarize(y_val, classes=[0, 1, 2])
class_labels = ['Not Congested', 'Moderately Congested', 'Heavily Congested']
roc_data = {}
"""
# Visualizing the results in a confusion matrix
confusion_mat_log = confusion_matrix(y_val, y_val_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_mat_log, annot=True, fmt='d', cmap='Blues',
xticklabels=['Not Congested', 'Moderately Congested', 'HeavilyCongested'],
yticklabels=['Not Congested', 'Moderately Congested', 'HeavilyCongested'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig("confuusio.png")
#plt.show()
"""
# Visualizing the ROC curves for our SVM model
for i in range(len(class_labels)):
    fpr, tpr, _ = roc_curve(y_val_bin[:, i], y_val_prob[:, i])
    roc_auc = auc(fpr, tpr)
    roc_data[i] = {'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc}
"""
# Plotting the ROC curves for each class and the AUC values
plt.figure(figsize=(8, 6))
for i in range(len(class_labels)):
plt.plot(roc_data[i]['fpr'], roc_data[i]['tpr'], lw=2, label=f'ROC curve({class_labels[i]}) (AUC = {roc_data[i]["roc_auc"]:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for SVM')
plt.legend(loc='lower right')
plt.savefig("ROCCI.png")
plt.show()
"""
# Computing the accuracy scores
accuracy_val = accuracy_score(y_val, y_val_pred)
training_accuracy_svm = accuracy_score(y_train, y_train_pred)
# Computing the hinge losses
hinge_loss_train = hinge_loss(y_train, svm.decision_function(X_train))
hinge_loss_val = hinge_loss(y_val, svm.decision_function(X_val))
hinge_loss_test = hinge_loss(y_test, svm.decision_function(X_test))
