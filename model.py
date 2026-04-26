import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# load dataset
df = pd.read_csv("telecom_churn_data (1).csv")

# remove missing values
df = df.dropna()

# keep only numeric columns
df = df.select_dtypes(include=['int64','float64'])

# split data
X = df.drop(df.columns[-1], axis=1)
y = df[df.columns[-1]]

# train model
model = LinearRegression()
model.fit(X, y)

# save model
pickle.dump(model, open("model.pkl", "wb"))

print("model.pkl created successfully")