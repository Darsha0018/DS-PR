import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score


df = pd.read_csv("datasets/Social_Network_Ads.csv")
print(df.head())

df.info()
print(df.shape) 
print(df.isnull().sum())

X = df.drop('Purchased', axis=1)
y = df['Purchased'] 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
print(y_pred)   

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

TN = 65
FP = 3
FN = 8
TP = 24


accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

error_rate = 1 - accuracy
print("Error Rate:", error_rate)


precision = TP / (TP + FP)
print("Precision:", precision)


recall = TP / (TP + FN)
print("Recall:", recall)