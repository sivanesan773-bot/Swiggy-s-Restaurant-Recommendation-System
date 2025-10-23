import pandas as pd
import numpy as np
from geopy.geocoders import Nominatim
import time
geolocator = Nominatim(user_agent="city_to_state")


df = pd.read_csv('swiggy.csv')

# print(df.info)
# print(df.isnull().sum())
def rating_and_rating_count_regularization(x):
    if x == 'Too Few Ratings' :
        return np.random.uniform(1,19)
    elif x == '20+ ratings' :
        return np.random.uniform(20,49)
    elif x == '50+ ratings' :
        return np.random.uniform(50,99)
    elif x == '100+ ratings' :
        return np.random.uniform(100,499)
    elif x == '500+ ratings' :
        return np.random.uniform(500,999)
    elif x == '1K+ ratings' :
        return np.random.uniform(1000,4999)
    elif x == '5K+ ratings' :
        return np.random.uniform(5000,9999)
    elif x == '10K+ ratings' :
        return np.random.uniform(10000,20000)


df = df.dropna()
df = df.drop_duplicates()
df['rating'] = df['rating'].apply(
    lambda x: round(np.random.uniform(1.0, 3.5), 1) if x == '--' else x
)
df['rating'] = df['rating'].astype(float)

df['rating_count'] = df["rating_count"].apply(rating_and_rating_count_regularization)
df['rating_count'] = df['rating_count'].astype(int)

df['cost'] = df['cost'].astype(str)
df['cost'] = df['cost'].str.replace(r'[^0-9.]', '', regex=True)  # remove all non-numeric chars
df['cost'] = df['cost'].astype(int)



# Split the city column
df[['city', 'state']] = df['city'].str.split(',', n=1, expand=True)

# Replace missing state values with 'N/A'
df['state'] = df['state'].fillna('N/A')
df = df.drop(['lic_no', 'link', 'address','menu'], axis=1)
df.to_csv('swiggy_clean_csv.csv', index=False, encoding="utf-8")




# getting unique value for rating count
# rating_count = df['rating_count'].to_list()
# unique_value = set(rating_count)
# print(unique_value)

