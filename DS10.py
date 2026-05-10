import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("datasets/iris.csv")
print(df.head())

print(df.info())
print(df.isnull().sum())

sns.pairplot(df, hue='species')
plt.show()

df.hist(figsize=(10, 8))
plt.suptitle("Histograms of Iris Dataset Features")
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(data=df.iloc[:, 0:4])
plt.title("Boxplots of Iris Dataset Features")
plt.show()



