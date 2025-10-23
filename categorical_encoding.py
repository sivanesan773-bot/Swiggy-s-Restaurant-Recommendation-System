import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('swiggy_clean_csv.csv')

categorical_cols = ['name', 'city', 'cuisine', 'state']

le = LabelEncoder()

# df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

# print(df_encoded.head())

for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

df.to_pickle('encoder.pkl')
df.to_csv('swiggy_encoded_csv.csv', index=False, encoding="utf-8")