import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    # skipinitialspace=True handles common " Private" vs "Private" issues in this dataset
    df = pd.read_csv(path, skipinitialspace=True)
    return df

def preprocess_data(df):
    # 1. Clean the target column safely
    # This handles '>50K', '>50K.', or leading spaces
    df['income'] = df['income'].astype(str).str.contains('>50K').astype(int)

    # 2. Separate Features and Target
    X = df.drop('income', axis=1)
    y = df['income']

    # 3. CONVERT ALL TEXT COLUMNS TO NUMBERS (Fixes the 'Private' error)
    # This replaces your LabelEncoder manual steps for every column
    X = pd.get_dummies(X)

    # 4. Now that everything is numeric, scaling will work
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, X.columns

