import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

titanic = sns.load_dataset('titanic')
print(titanic.head())

print(titanic.info())

print(titanic.isnull().sum())

sns.boxplot(
    x='sex',
    y='age',
    hue='survived',
    data=titanic
)
plt.title("Age Distribution by Gender and Survival")
plt.show()

