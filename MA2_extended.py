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
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

GME_df=pd.read_csv('GME_stock.csv')
GME_df = GME_df.round(2)
GME_df['date'] = pd.to_datetime(GME_df['date'])
GME_df.sort_values('date', inplace=True)
GME_df.reset_index(drop=True, inplace=True)
GME_df['volume'] = GME_df['volume'].astype(int)

X = GME_df[['open_price', 'high_price', 'low_price', 'volume', 'adjclose_price']]
y = GME_df['close_price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

for model in [
    LinearRegression(),
    DecisionTreeRegressor(random_state=42),
    RandomForestRegressor(random_state=42),
    GradientBoostingRegressor(random_state=42)
]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(model.__class__.__name__)
    print("  R²:", round(r2_score(y_test, y_pred), 3))
    print("  MAE:", round(mean_absolute_error(y_test, y_pred), 3))
    print()
