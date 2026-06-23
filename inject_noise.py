import pandas as pd
import numpy as np
import random

def inject_noise():
    print("Loading clean FIFA dataset...")
    df = pd.read_csv("raw_fifa_data.csv")
    
    # To keep the application fast and responsive for a beginner,
    # we sample 5,000 random records.
    print("Sampling 5,000 records for the training project...")
    df_sample = df.sample(n=5000, random_state=42).copy()
    
    # 1. Inject Duplicates (duplicate 150 rows)
    print("Injecting duplicates...")
    dup_indices = df_sample.index[:150]
    df_duplicates = df_sample.loc[dup_indices]
    df_messy = pd.concat([df_sample, df_duplicates], ignore_index=True)
    
    # 2. Inject Missing Values (NaNs) in key columns
    print("Injecting missing values...")
    # Set ~8% of ages to NaN
    age_null_indices = df_messy.sample(frac=0.08, random_state=10).index
    df_messy.loc[age_null_indices, 'age'] = np.nan
    
    # Set ~10% of market values to NaN
    mv_null_indices = df_messy.sample(frac=0.10, random_state=20).index
    df_messy.loc[mv_null_indices, 'market_value_eur'] = np.nan
    
    # Set ~5% of positions to NaN
    pos_null_indices = df_messy.sample(frac=0.05, random_state=30).index
    df_messy.loc[pos_null_indices, 'position'] = np.nan
    
    # Set ~6% of preferred foot to NaN
    foot_null_indices = df_messy.sample(frac=0.06, random_state=40).index
    df_messy.loc[foot_null_indices, 'preferred_foot'] = np.nan
    
    # Set ~7% of player ratings to NaN
    rating_null_indices = df_messy.sample(frac=0.07, random_state=50).index
    df_messy.loc[rating_null_indices, 'player_rating'] = np.nan

    # 3. Inject Outliers
    print("Injecting outliers...")
    # We will set a few ages to negative values or extreme values
    extreme_indices = df_messy.sample(n=30, random_state=60).index
    for i, idx in enumerate(extreme_indices):
        if i % 3 == 0:
            df_messy.loc[idx, 'age'] = -5  # Negative age outlier
        elif i % 3 == 1:
            df_messy.loc[idx, 'age'] = 135  # Extreme high age outlier
        else:
            df_messy.loc[idx, 'player_rating'] = 999.0  # Player rating outlier

    # Also inject some extreme market values or minutes played
    more_extreme = df_messy.sample(n=10, random_state=70).index
    df_messy.loc[more_extreme, 'minutes_played'] = 99999  # Outlier minutes

    # 4. Inject Text Inconsistencies (preferred_foot: Left, Right)
    print("Injecting text inconsistencies...")
    # Map 'preferred_foot' into mixed case / abbreviations
    inconsistent_foot = []
    for val in df_messy['preferred_foot']:
        if pd.isna(val):
            inconsistent_foot.append(val)
        elif val == 'Left':
            inconsistent_foot.append(random.choice(['Left', 'left', 'L', 'LEFT', 'l']))
        elif val == 'Right':
            inconsistent_foot.append(random.choice(['Right', 'right', 'R', 'RIGHT', 'r']))
        else:
            inconsistent_foot.append(val)
    df_messy['preferred_foot'] = inconsistent_foot

    # Map 'position' to mixed case abbreviations
    inconsistent_pos = []
    for val in df_messy['position']:
        if pd.isna(val):
            inconsistent_pos.append(val)
        elif val == 'Goalkeeper':
            inconsistent_pos.append(random.choice(['Goalkeeper', 'GK', 'gk', 'GOALKEEPER']))
        elif val == 'Defender':
            inconsistent_pos.append(random.choice(['Defender', 'DF', 'def', 'DEFENDER']))
        elif val == 'Midfielder':
            inconsistent_pos.append(random.choice(['Midfielder', 'MF', 'mid', 'MIDFIELDER']))
        elif val == 'Forward':
            inconsistent_pos.append(random.choice(['Forward', 'FW', 'fwd', 'FORWARD']))
        else:
            inconsistent_pos.append(val)
    df_messy['position'] = inconsistent_pos

    # Save to a new CSV file
    df_messy.to_csv("messy_fifa_data.csv", index=False)
    print(f"Messy dataset generated and saved to: messy_fifa_data.csv")
    print(f"Messy dataset shape: {df_messy.shape}")

if __name__ == "__main__":
    inject_noise()
