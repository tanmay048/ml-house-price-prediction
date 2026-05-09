import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/house_prices.csv")

print("\nDATASET LOADED SUCCESSFULLY!")

# -----------------------------------
# BASIC INFORMATION
# -----------------------------------

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns)

# -----------------------------------
# MISSING VALUES
# -----------------------------------

print("\nMISSING VALUES:")
print(df.isnull().sum())

# -----------------------------------
# DUPLICATE VALUES
# -----------------------------------

duplicates = df.duplicated().sum()

print("\nDUPLICATE ROWS:")
print(duplicates)

# Remove duplicates
df = df.drop_duplicates()

print("\nSHAPE AFTER REMOVING DUPLICATES:")
print(df.shape)

# -----------------------------------
# DATA TYPES
# -----------------------------------

print("\nDATA TYPES:")
print(df.dtypes)

# -----------------------------------
# BASIC STATISTICS
# -----------------------------------

print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# -----------------------------------
# SAVE CLEANED DATA
# -----------------------------------

df.to_csv("data/processed/cleaned_data.csv", index=False)

print("\nCLEANED DATA SAVED SUCCESSFULLY!")