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


def new(tasknumber):
    print("\n\n\n Task: " + tasknumber + "\n\n\n")

def space():
    print("\n\n")

new("1")
# 1: Read the CSV file in Pandas and create a DataFrame named Grc_df. What 
# is the number of rows and columns in Grc_df? Print the first 10 
# and last 10 rows of Grc_df.

Grc_df = pd.read_csv('Grocery_dataset.csv') # Read csv


num_rows, num_cols = Grc_df.shape # Get number of rows and columns
print(f'Number of rows: {num_rows}, Number of columns: {num_cols}')

print("First 10 rows:") # Print first 10 rows
display(Grc_df.head(10))

print("Last 10 rows:") # Print last 10 rows
display(Grc_df.tail(10))

new("2")
# 2. Are there any null values in the Grc_df? If yes, then in which columns
# and how many? Finally, handle these null values using any strategy shown 
# during the labs.

print("Original table")
space()
Grc_df.info() # Check for null values
space()
print(Grc_df.isnull().sum())
space()

print("Dropped table")
space
Grc_df_noNulls = Grc_df.dropna() # Handle null values by dropping rows with nulls
Grc_df_noNulls.info()
space()
print(Grc_df_noNulls.isnull().sum()) # Count null values in each column
space()


print("Filled table")
space()
Grc_df_filled = Grc_df.fillna(Grc_df.median(numeric_only=True, skipna=True))  # Handle null values by filling with mean (imputation)
Grc_df_filled['Outlet_Size'] = Grc_df_filled['Outlet_Size'].fillna(Grc_df['Outlet_Size'].mode()[0]) # Fill categorical column with mode
Grc_df_filled.info()
space()
print(Grc_df_filled.isnull().sum()) # Count null values in each column
space()

new("3")
# 3. How many unique Outlet Sizes are there in the Grc_df? Which outlet size is maximum, and which is minimum?
unique_outlet_sizes = Grc_df_filled['Outlet_Size'].nunique() # Count unique outlet sizes
list_outlet_sizes = Grc_df_filled['Outlet_Size'].unique() # List unique outlet sizes

print(f'Number of unique Outlet Sizes: {unique_outlet_sizes}')
print(f'Unique Outlet Sizes: {list_outlet_sizes}')


new("4")
# 3. How many unique Item Fat Content types are in the Grc_df? List them. Do you see any issues with the Item Fat Content types? If yes, then handle this issue.

unique_fat_contents = Grc_df_filled['Item_Fat_Content'].nunique() # Count unique fat content types
list_fat_contents = Grc_df_filled['Item_Fat_Content'].unique() # List unique fat content types
print(f'Number of unique Item Fat Content types: {unique_fat_contents}')
print(f'Unique Item Fat Content types: {list_fat_contents}')
space()

# Handle inconsistent labels
Grc_df_filled['Item_Fat_Content'] = Grc_df_filled['Item_Fat_Content'].replace({'LF': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular'})
list_fat_contents = Grc_df_filled['Item_Fat_Content'].unique() # List corrected unique fat content types
unique_fat_contents = Grc_df_filled['Item_Fat_Content'].nunique() # Count unique fat content types
print(f'Number of unique Item Fat Content types: {unique_fat_contents}')
print(f'Corrected Unique Item Fat Content types: {list_fat_contents}')

new("5")
# 5. Drop the columns having index values of 0, 6 and create a new DataFrame Grc_new_df.
Grc_new_df = Grc_df_filled.drop(Grc_df_filled.columns[[0, 6]], axis=1) # Drop columns by index
print("New DataFrame after dropping columns with index 0 and 6:")
display(Grc_new_df.head(10))

new("6")
# 6. Using different Supermarket type listed in the column Outlet_Type create two different DataFrames from Grc_new_df. Name these DataFrames as SupType_1 and SupType_2.

list_supermarket_types = Grc_new_df['Outlet_Type'].unique() # List unique supermarket types
print(f'Unique Supermarket Types: {list_supermarket_types}')
SupType_1 = Grc_new_df[Grc_new_df['Outlet_Type'] == list_supermarket_types[0]] # Filter for first supermarket type
SupType_2 = Grc_new_df[Grc_new_df['Outlet_Type'] == list_supermarket_types[1]] # Filter for second supermarket type

new("7")
# 7. Using Seaborn ("ggplot style") create a (2,1) subplot of a box plot showing 5-point summary of the column Item_MRP for SupType_1 and SupType_2.
#  Which Outlet Type has a higher median MRP? Are there any outliers?


plt.style.use('ggplot')

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Boxplot for SupType_1
sns.boxplot(x='Item_MRP', data=SupType_1, ax=axes[0])
axes[0].set_title('5-Point Summary of Item_MRP for Supermarket Type 1')
axes[0].set_xlabel('Item MRP')

# Boxplot for SupType_2
sns.boxplot(x='Item_MRP', data=SupType_2, ax=axes[1])
axes[1].set_title('5-Point Summary of Item_MRP for Supermarket Type 2')
axes[1].set_xlabel('Item MRP')
print(SupType_1['Item_MRP'].median(), SupType_2['Item_MRP'].median())
plt.tight_layout()
plt.show()



new("8")

# 8. Concatenate the DataFrames SupType_1 and SupType_2 to create a new DataFrame Grc_Concat_df and sort it in ascending
# order based on the column Item_Outlet Sales. What is the Outlet_Location_type of the store with the lowest sales?

Grc_Concat_df = pd.concat([SupType_1, SupType_2]) # Concatenate the two DataFrames

Grc_Concat_df = Grc_Concat_df.sort_values(by='Item_Outlet_Sales', ascending=True) # Sort by Item_Outlet_Sales in ascending order

Grc_Concat_df = Grc_Concat_df.reset_index(drop=True) # Reset index after sorting
display(Grc_Concat_df.head(10)) # Display first 10 rows of sorted DataFrame

lowest_sales_location_type = Grc_Concat_df.loc[0, 'Outlet_Location_Type'] # Get Outlet_Location_Type of store with lowest sales
print(f'Outlet_Location_Type of the store with the lowest sales: {lowest_sales_location_type}')

new("9")
# 9. Using columns Outlet_Size and Outlet_Location_Type to create a multiple index for Grc_Concat_df.
Grc_Concat_df.set_index(['Outlet_Size', 'Outlet_Location_Type'], inplace=True)
Grc_Concat_df.sort_index(inplace=True)
print("Multiple index created successfully for Grc_Concat_df.")

# Display the first 10 rows to see the new multiple index
print("\nTop 10 rows of the DataFrame with the new multiple index:")
display(Grc_Concat_df.head(10))
Grc_Concat_df.to_csv("output.csv")



new("10")
# 10. Cut the column Item_Weight of Grc_Concat_df into 10 buckets and compute each bucket's mean, minimum, maximum, and count.
Grc_Concat_df_reset = Grc_Concat_df.reset_index() # Reset index to access Item_Weight column
display(Grc_Concat_df_reset.head(10))

Grc_Concat_df_reset['Weight_Bucket'] = pd.cut(Grc_Concat_df_reset['Item_Weight'], bins=10) # Cut Item_Weight into 10 buckets
display(Grc_Concat_df_reset.head(10))
bucket_stats = Grc_Concat_df_reset.groupby('Weight_Bucket',  observed=True)['Item_Weight'].agg(['mean', 'min', 'max', 'count']) # Compute stats for each bucket
print("Statistics for each Item_Weight bucket:")
display(bucket_stats)
