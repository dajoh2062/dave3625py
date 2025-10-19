import math
import types
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
from IPython.display import display
import re
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import confusion_matrix
from sklearn.metrics import r2_score, mean_absolute_error


# Load the GME stock data, and display basic info and null value counts
GME_df=pd.read_csv('GME_stock.csv')
GME_df.info()
print()
print(GME_df.isnull().sum())
print()

# Trim the dataset.
GME_df = GME_df.round(2)
GME_df['date'] = pd.to_datetime(GME_df['date'])
GME_df.sort_values('date', inplace=True)
GME_df.reset_index(drop=True, inplace=True)
GME_df['volume'] = GME_df['volume'].astype(int)

# Save the trimmed dataset to a new CSV file to inspect.
GME_df.to_csv("GME_stock_trimmed.csv", index=False)



# Use these columns as input features
X = GME_df[['open_price', 'high_price', 'low_price', 'volume', 'adjclose_price']]

# Use closing price as target
y = GME_df['close_price']



train_df, test_df = train_test_split(GME_df, test_size=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("R² score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

sample = [[200, 210, 195, 5000000, 200]]
prediction = model.predict(sample)
print(f"Predicted close price: ${prediction[0]:.2f}")