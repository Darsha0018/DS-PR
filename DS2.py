import pandas as pd
import numpy as np

data = {
    'Name': ['Amit', 'Neha', 'Ravi', 'Priya', 'Karan', 'Sneha', 'Raj'],
    'Maths': [85, 90, np.nan, 95, 40, 500, 78],
    'Science': [88, 92, 85, np.nan, 35, 96, 80],
    'English': [75, 85, 80, 70, 30, 90, np.nan],
    'Attendance': [90, 95, 85, 80, 75, 110, 88]
}

df = pd.DataFrame(data)

print(df)

print(df.isnull().sum())

df['Maths'].fillna(df['Maths'].mean(), inplace=True)
df['Science'].fillna(df['Science'].mean(), inplace=True)
df['English'].fillna(df['English'].mean(), inplace=True)

print(df)


print(df[df['Attendance'] > 100])
df.loc[df['Attendance'] > 100, 'Attendance'] = 100

print(df)

Q1 = df['Maths'].quantile(0.25)
Q3 = df['Maths'].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

outliers = df[(df['Maths'] < lower_limit) | (df['Maths'] > upper_limit)]

print(outliers)


df = df[(df['Maths'] >= lower_limit) & (df['Maths'] <= upper_limit)]
print(df)


df['Attendance'] = (df['Attendance'] - df['Attendance'].min()) / (df['Attendance'].max() - df['Attendance'].min())
print(df['Attendance'])