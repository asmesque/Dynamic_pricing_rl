import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── Step 1: Load the data ──────────────────────────────────────────
df = pd.read_csv("data/retail_price.csv")

# ── Step 2: Basic overview ─────────────────────────────────────────
print("Shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nFirst 3 rows:")
print(df.head(3))
print("\nMissing values:")
print(df.isnull().sum())
print("\nData types:")
print(df.dtypes)