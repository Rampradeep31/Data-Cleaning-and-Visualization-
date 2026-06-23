import pandas as pd
import numpy as np

def clean_data_programmatically():
    print("==================================================")
    print("     FIFA 2026 PLAYER PERFORMANCE DATA CLEANER     ")
    print("==================================================")
    
    # 1. LOAD THE DATASET
    # Pandas reads the CSV file into a DataFrame
    input_file = "messy_fifa_data.csv"
    print(f"1. Loading dataset '{input_file}'...")
    df = pd.read_csv(input_file)
    print(f"   Initial Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("-" * 50)

    # 2. IDENTIFY DUPLICATES
    # We find how many rows are exact duplicates of other rows
    duplicates_count = df.duplicated().sum()
    print(f"2. Checking for Duplicate Rows...")
    print(f"   Number of duplicate rows found: {duplicates_count}")
    
    if duplicates_count > 0:
        # df.drop_duplicates() removes identical rows, keeping the first occurrence
        df.drop_duplicates(inplace=True)
        print("   -> Running: df.drop_duplicates(inplace=True)")
        print(f"   New Shape after removing duplicates: {df.shape[0]} rows")
    print("-" * 50)

    # 3. IDENTIFY AND HANDLE MISSING VALUES (NULLS)
    print("3. Checking for Missing Values (NaN) in Key Columns...")
    key_cols = ['age', 'position', 'preferred_foot', 'market_value_eur', 'player_rating']
    
    # Print null count per key column
    for col in key_cols:
        null_count = df[col].isnull().sum()
        print(f"   Column '{col}' has {null_count} missing values")
        
    print("\n   Cleaning missing values:")
    
    # Impute 'age' with Median (median is robust to outliers)
    age_median = df['age'].median()
    df['age'] = df['age'].fillna(age_median)
    print(f"   -> Imputing missing 'age' with MEDIAN ({age_median})")
    print("      Code: df['age'] = df['age'].fillna(df['age'].median())")

    # Impute 'market_value_eur' with Mean (average value)
    mv_mean = df['market_value_eur'].mean()
    df['market_value_eur'] = df['market_value_eur'].fillna(mv_mean)
    print(f"   -> Imputing missing 'market_value_eur' with MEAN ({mv_mean:.2f})")
    print("      Code: df['market_value_eur'] = df['market_value_eur'].fillna(df['market_value_eur'].mean())")

    # Impute 'player_rating' with Mean
    rating_mean = df['player_rating'].mean()
    # Note: we filter rating > 100 first to avoid skewing the mean with rating = 999 outlier
    clean_ratings = df[df['player_rating'] <= 100]['player_rating']
    rating_mean = clean_ratings.mean() if not clean_ratings.empty else 75.0
    df['player_rating'] = df['player_rating'].fillna(rating_mean)
    print(f"   -> Imputing missing 'player_rating' with MEAN (excluding outliers: {rating_mean:.2f})")
    print("      Code: df['player_rating'] = df['player_rating'].fillna(mean_rating)")

    # Impute categorical 'preferred_foot' with Mode (most common category)
    foot_mode = df['preferred_foot'].mode()[0] if not df['preferred_foot'].dropna().empty else "Right"
    df['preferred_foot'] = df['preferred_foot'].fillna(foot_mode)
    print(f"   -> Imputing missing 'preferred_foot' with MODE ('{foot_mode}')")
    print("      Code: df['preferred_foot'] = df['preferred_foot'].fillna(df['preferred_foot'].mode()[0])")

    # Impute categorical 'position' with Mode
    pos_mode = df['position'].mode()[0] if not df['position'].dropna().empty else "Defender"
    df['position'] = df['position'].fillna(pos_mode)
    print(f"   -> Imputing missing 'position' with MODE ('{pos_mode}')")
    print("      Code: df['position'] = df['position'].fillna(df['position'].mode()[0])")
    print("-" * 50)

    # 4. STANDARDIZE TEXT VALUES (INCONSISTENT STRINGS)
    print("4. Standardizing Inconsistent Categorical Text Values...")
    
    # Standardize 'preferred_foot'
    def standardize_foot(val):
        val_str = str(val).strip().lower()
        if val_str in ['left', 'l', 'lefty', 'lft']:
            return 'Left'
        if val_str in ['right', 'r', 'righty', 'rgt']:
            return 'Right'
        return val

    print("   Standardizing 'preferred_foot' (e.g. mapping 'L', 'left', 'l' -> 'Left')")
    df['preferred_foot'] = df['preferred_foot'].apply(standardize_foot)
    print("   Code: df['preferred_foot'] = df['preferred_foot'].apply(standardize_function)")

    # Standardize 'position'
    def standardize_position(val):
        val_str = str(val).strip().upper()
        if val_str in ['GK', 'GOALKEEPER']:
            return 'Goalkeeper'
        if val_str in ['DF', 'DEFENDER']:
            return 'Defender'
        if val_str in ['MF', 'MIDFIELDER', 'MID']:
            return 'Midfielder'
        if val_str in ['FW', 'FORWARD', 'FWD']:
            return 'Forward'
        return val

    print("   Standardizing 'position' (e.g. mapping 'GK', 'gk' -> 'Goalkeeper')")
    df['position'] = df['position'].apply(standardize_position)
    print("   Code: df['position'] = df['position'].apply(standardize_position_function)")
    print("-" * 50)

    # 5. REMOVE OUTLIERS
    print("5. Removing Outliers...")
    before_outliers = len(df)
    
    # We remove age outliers (negative ages and ages over 45)
    df = df[(df['age'] >= 15) & (df['age'] <= 45)]
    print("   -> Filtering 'age' between 15 and 45 years (removes -5 and 135)")
    print("      Code: df = df[(df['age'] >= 15) & (df['age'] <= 45)]")
    
    # We remove player_rating outliers (ratings over 100, which we injected as 999.0)
    df = df[df['player_rating'] <= 100]
    print("   -> Filtering 'player_rating' <= 100 (removes 999.0 ratings)")
    print("      Code: df = df[df['player_rating'] <= 100]")

    # We remove minutes_played outliers (minutes played over 1000)
    df = df[df['minutes_played'] <= 1000]
    print("   -> Filtering 'minutes_played' <= 1000 (removes 99999 minutes)")
    print("      Code: df = df[df['minutes_played'] <= 1000]")

    after_outliers = len(df)
    print(f"   Removed {before_outliers - after_outliers} outlier records.")
    print("-" * 50)

    # 6. EXPORT CLEAN DATASET
    output_file = "cleaned_fifa_data_cli.csv"
    print(f"6. Exporting cleaned dataset to '{output_file}'...")
    df.to_csv(output_file, index=False)
    print(f"   Final Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("==================================================")
    print("         DATA CLEANING SUCCESSFUL! [COMPLETED]    ")
    print("==================================================")

if __name__ == "__main__":
    clean_data_programmatically()
