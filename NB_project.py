#  ==============================================
#  CATEGORICAL NAIVE BAYES - APP REVIEW PREDICTION
#  ==============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)

df = pd.read_csv("app_review.csv")

print("====================")
print("FIRST 5 ROWS  : ")
print("====================")
print(df.head())

print("====================")
print("DATASET SHAPE  : ")
print("====================")
print(df.shape)

print("====================")
print("COLUMN NAMES  : ")
print("====================")
print(df.columns)

print("====================")
print("MISSING VALUES")
print("====================")
print(df.isnull().sum())

df = df.dropna()
print("==============================================")
print("REMOVED MISSING VALUES SUCCESSFULLY")
print("==============================================")

categorical_columns = ["App_Name","Device_Type","Usage_Frequency","Subscription","Performance","Interface","Issue_Type"]

x = df[categorical_columns]

y = df["Sentiment"]

le = LabelEncoder()
for col in categorical_columns:
    x[col] = le.fit_transform(x[col])

y = le.fit_transform(y)
print("=================================")
print("ENCODING COMPLETED")
print("=================================")
print(x.head())
print(y[:10])

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print("==================")
print("TRAIN TEST SPLIT")
print("==================")
print("x_train shape  : ", x_train.shape)
print("x_test shape  : ", x_test.shape)
print("y_train shape  : ", y_train.shape)
print("y_test shape  : ", y_test.shape)

model = CategoricalNB()
model.fit(x_train, y_train)
print("==========================")
print("Model Training Completed")
print("===========================")

y_pred = model.predict(x_test)
print("=======================")
print("Prediction Completed")
print("=======================")
print(y_pred[:10])

accuracy = accuracy_score(y_test, y_pred)
print("====================================")
print("MODEL ACCURACY")
print("====================================")
print("Accuracy :", accuracy)
print("Accuracy % :", accuracy * 100)

print("====================================")
print("CLASSIFICATION REPORT")
print("====================================")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("====================================")
print("CONFUSION MATRIX")
print("====================================")
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(cm,annot=True,fmt="d")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Categorical Naive Bayes - Confusion Matrix")
plt.show()