import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

titanic = sns.load_dataset('titanic')
print(titanic.head())

print(titanic.info())

sns.countplot(x='survived', data=titanic)
plt.title("Survival Count")
plt.show()


sns.countplot(x='survived', hue='sex', data=titanic)
plt.title("Survival Based on Gender")
plt.show()


sns.countplot(x='survived', hue='class', data=titanic)
plt.title("Survival Based on Passenger Class")
plt.show()


plt.hist(titanic['fare'], bins=30)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")
plt.show()