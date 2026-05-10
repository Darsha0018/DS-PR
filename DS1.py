import pandas as pd
import numpy as np
# Load dataset
df = pd.read_csv("titanic.csv")

# Display first 5 rows
print(df.head())

print(df.isnull().sum())

print(df.describe())

print(df.info())

print("Shape of Dataset:", df.shape)

print(df.dtypes)
df['Age'] = df['Age'].fillna(0)
df['Age'] = df['Age'].astype(int)

print(df['Age'].dtypes)
df['Fare'] = (df['Fare'] - df['Fare'].min()) / (df['Fare'].max() - df['Fare'].min())

print(df['Fare'].head())
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

print(df['Sex'].head())