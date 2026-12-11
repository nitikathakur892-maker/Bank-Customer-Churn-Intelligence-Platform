import pandas as pd
df=pd.read_csv("../data/bank_churn.csv")
print(df.head())

print("Dataset Shape:", df.shape) #gives us the number of rows and columns.

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print(df.info()) #All column names.

print("Missing values:") #checks every cell for missing values.
print(df.isnull().sum()) #- counts how many missing values exist in each column.

print("Duplicate records:", df.duplicated().sum())
print("Customer churn distribution:")
print(df["Exited"].value_counts())
total_customers = len(df)

churned_customers = (df["Exited"] == 1).sum()

churn_rate = (churned_customers / total_customers) * 100

print("Total Customers:", total_customers)
print("Churned Customers:", churned_customers)
print("Churn Rate:", round(churn_rate, 2), "%")

print("Total Customer IDs:", df["CustomerId"].count())

print("Unique Customer IDs:", df["CustomerId"].nunique())

print("Duplicate Customer IDs:", df["CustomerId"].duplicated().sum())

#Start Exploratory Data Analysis (EDA)
print("Customers by Geography:")
print(df["Geography"].value_counts())

country_churn = df.groupby("Geography")["Exited"].mean() * 100

print("Churn Rate by Country:")
print(country_churn.round(2))

country_analysis = df.groupby("Geography")["Exited"].agg(
    Total_Customers="count",
    Churned_Customers="sum"
)

print(country_analysis)

import matplotlib.pyplot as plt

country_churn = df.groupby("Geography")["Exited"].mean() * 100

ax = country_churn.plot(kind="bar")

plt.title("Customer Churn Rate by Country")
plt.xlabel("Country")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)

for bar in ax.patches:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()

#Analyse customer age

print("Average Customer Age:", df["Age"].mean())

print("Youngest Customer:", df["Age"].min())

print("Oldest Customer:", df["Age"].max())

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[17, 30, 45, 60, 100],
    labels=["Young", "Adult", "Middle-aged", "Senior"]
)

print(df["Age_Group"].value_counts())

age_churn = df.groupby("Age_Group", observed=False)["Exited"].mean() * 100

print("Churn Rate by Age Group:")
print(age_churn.round(2))

age_churn = df.groupby("Age_Group", observed=False)["Exited"].mean() * 100

print("Churn Rate by Age Group:")
print(age_churn.round(2))

age_churn = df.groupby("Age_Group", observed=False)["Exited"].mean() * 100

print("Churn Rate by Age Group:")
print(age_churn.round(2))