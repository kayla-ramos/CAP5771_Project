import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#setting visual style for plots
#sns.set_theme(style="whitegrid")

#####load data#####
df = pd.read_csv('../data/raw/adult.data.txt', sep=',', header=None)

#####initial inspection#####
#dataset shape
print("-----Dataset Shape-----")
print(f"rows: {df.shape[0]}, columns: {df.shape[1]}")

#head
print("-----Head (first five rows)-----")
print(df.head(5))

#datatypes and non-null counts
print("-----Datatypes and Non-null counts)-----")
print(df.info(), "\n")

#summary statistics (numerical)
print("-----Summary Statistics (numerical)-----")
print(df.describe().T, "\n")

#summary statistics (categorical)
print("-----Summary Statistics (categorical)-----")
print(df.describe(include=["object", "category"]).T, "\n")

#####data quality check#####
print("-----Missing Values-----")
missing = df.isnull().sum()
missing_percent = (missing/len(df))*100
missing_df = pd.DataFrame({"Missing Count": missing, "Percentage": missing_percent})
print(missing_df[missing_df["Missing Count"] > 0], "\n")

#####duplicated rows#####
print("-----Duplicated Rows-----")
print(f"Total Duplicated Rows: {df.duplicated().sum()}\n")

