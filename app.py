import os
import shutil
import pandas as pd
import numpy as np
import matplotlib
# Use the non-interactive Agg backend so Matplotlib doesn't try to open windows
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, redirect, url_for, send_file, flash

app = Flask(__name__)
app.secret_key = "data_cleaning_secret_key"  # Required for flash messages

# Ensure directories exist
os.makedirs("static/plots", exist_ok=True)
os.makedirs("templates", exist_ok=True)

RAW_FILE = "messy_fifa_data.csv"
ACTIVE_FILE = "active_fifa_data.csv"

# We focus on a subset of key columns for UI preview and analysis to keep it simple for beginners
KEY_COLUMNS = [
    'player_id', 'player_name', 'age', 'nationality', 'position', 
    'preferred_foot', 'market_value_eur', 'player_rating', 'minutes_played', 
    'goals', 'assists', 'tournament_rating'
]

def reset_dataset():
    """Resets the active dataset by copying the messy dataset."""
    if os.path.exists(RAW_FILE):
        shutil.copy(RAW_FILE, ACTIVE_FILE)
        print("Active dataset reset to messy version.")
    else:
        print(f"Error: {RAW_FILE} not found!")

# Initialize active file if not present
if not os.path.exists(ACTIVE_FILE):
    reset_dataset()

def load_data():
    """Helper to load the active dataset."""
    if not os.path.exists(ACTIVE_FILE):
        reset_dataset()
    return pd.read_csv(ACTIVE_FILE)

def save_data(df):
    """Helper to save the active dataset."""
    df.to_csv(ACTIVE_FILE, index=False)

def calculate_stats(df):
    """Calculates dataset statistics for the dashboard."""
    stats = {}
    stats['total_rows'] = len(df)
    stats['total_columns'] = len(df.columns)
    stats['duplicate_count'] = df.duplicated().sum()
    
    # Missing values in key columns
    nulls_per_col = df[KEY_COLUMNS].isnull().sum()
    stats['null_counts'] = nulls_per_col.to_dict()
    stats['total_nulls'] = df[KEY_COLUMNS].isnull().sum().sum()
    
    # Outlier counts (Age < 15 or > 45, Minutes played > 1000)
    age_outliers = ((df['age'] < 15) | (df['age'] > 45)).sum() if 'age' in df.columns else 0
    rating_outliers = (df['player_rating'] > 100).sum() if 'player_rating' in df.columns else 0
    mins_outliers = (df['minutes_played'] > 1000).sum() if 'minutes_played' in df.columns else 0
    
    stats['outlier_age_count'] = age_outliers
    stats['outlier_rating_count'] = rating_outliers
    stats['outlier_mins_count'] = mins_outliers
    stats['total_outliers'] = int(age_outliers + rating_outliers + mins_outliers)
    
    # Dynamic Data Health Score (scaled so it responds visibly to cleaning actions)
    # 1. Duplicates deduction (max 20 points; fully resolved when duplicate_count is 0)
    dup_deduct = min(20.0, (stats['duplicate_count'] / 10.0) * 20.0)
    
    # 2. Null values deduction (max 40 points; scaled relative to a maximum of 2,000 nulls)
    null_deduct = min(40.0, (stats['total_nulls'] / 2000.0) * 40.0)
    
    # 3. Outliers deduction (max 30 points; scaled relative to a maximum of 40 outliers)
    out_deduct = min(30.0, (stats['total_outliers'] / 40.0) * 30.0)
    
    # 4. Text inconsistencies deduction (max 10 points; 5 points per messy column)
    text_deduct = 0.0
    if stats['foot_is_messy']:
        text_deduct += 5.0
    if stats['pos_is_messy']:
        text_deduct += 5.0
        
    total_deduction = dup_deduct + null_deduct + out_deduct + text_deduct
    stats['health_score'] = max(10, min(100, int(100.0 - total_deduction)))
    
    # Inconsistent category counts
    if 'preferred_foot' in df.columns:
        unique_foot = df['preferred_foot'].dropna().unique()
        stats['foot_categories'] = sorted(list(unique_foot))
        stats['foot_is_messy'] = len(unique_foot) > 2
    else:
        stats['foot_is_messy'] = False
        stats['foot_categories'] = []
        
    if 'position' in df.columns:
        unique_pos = df['position'].dropna().unique()
        stats['pos_categories'] = sorted(list(unique_pos))
        stats['pos_is_messy'] = len(unique_pos) > 4
    else:
        stats['pos_is_messy'] = False
        stats['pos_categories'] = []

    return stats

def generate_static_plots(df):
    """Generates and saves standard visualization plots as static PNGs."""
    sns.set_theme(style="darkgrid")
    
    # 1. Missing Values Bar Chart
    plt.figure(figsize=(10, 5))
    nulls = df[KEY_COLUMNS].isnull().sum()
    nulls = nulls[nulls > 0]
    if len(nulls) > 0:
        sns.barplot(x=nulls.values, y=nulls.index, palette="mako")
        plt.title("Missing Value Counts by Key Columns", fontsize=14, color="#ffffff")
        plt.xlabel("Count of Missing Values", color="#ffffff")
    else:
        # If all clean
        plt.text(0.5, 0.5, "No Missing Values Found! Dataset Clean 🎉", 
                 horizontalalignment='center', verticalalignment='center', fontsize=14)
        plt.title("Missing Value Counts (All Clean!)", fontsize=14, color="#ffffff")
    
    # Style transparent/dark plot backgrounds for glassmorphic visual integration
    plt.gcf().patch.set_facecolor('#1a1a24')
    plt.gca().set_facecolor('#1e1e2d')
    plt.gca().tick_params(colors='#ffffff')
    plt.gca().xaxis.label.set_color('#ffffff')
    plt.gca().yaxis.label.set_color('#ffffff')
    plt.tight_layout()
    plt.savefig("static/plots/missing_data.png", facecolor='#1a1a24')
    plt.close()

    # 2. Age Distribution Chart (Boxplot + Histogram)
    plt.figure(figsize=(10, 5))
    valid_ages = df['age'].dropna()
    if len(valid_ages) > 0:
        sns.histplot(valid_ages, bins=30, kde=True, color="#06b6d4")
        plt.title("Player Age Distribution (Outliers Visible if Present)", fontsize=14, color="#ffffff")
        plt.xlabel("Age", color="#ffffff")
    else:
        plt.text(0.5, 0.5, "No Age Data Available", 
                 horizontalalignment='center', verticalalignment='center', fontsize=14)
        
    plt.gcf().patch.set_facecolor('#1a1a24')
    plt.gca().set_facecolor('#1e1e2d')
    plt.gca().tick_params(colors='#ffffff')
    plt.gca().xaxis.label.set_color('#ffffff')
    plt.gca().yaxis.label.set_color('#ffffff')
    plt.tight_layout()
    plt.savefig("static/plots/age_distribution.png", facecolor='#1a1a24')
    plt.close()

    # 3. Position Category Counts
    plt.figure(figsize=(10, 5))
    if 'position' in df.columns and len(df['position'].dropna()) > 0:
        sns.countplot(y=df['position'].fillna("Missing"), palette="viridis", order=df['position'].fillna("Missing").value_counts().index)
        plt.title("Distribution of Player Positions", fontsize=14, color="#ffffff")
        plt.xlabel("Count", color="#ffffff")
    else:
        plt.text(0.5, 0.5, "No Position Data Available", 
                 horizontalalignment='center', verticalalignment='center', fontsize=14)
        
    plt.gcf().patch.set_facecolor('#1a1a24')
    plt.gca().set_facecolor('#1e1e2d')
    plt.gca().tick_params(colors='#ffffff')
    plt.gca().xaxis.label.set_color('#ffffff')
    plt.gca().yaxis.label.set_color('#ffffff')
    plt.tight_layout()
    plt.savefig("static/plots/position_distribution.png", facecolor='#1a1a24')
    plt.close()

    # 4. Market Value vs Rating Scatter
    plt.figure(figsize=(10, 5))
    clean_mv_rating = df.dropna(subset=['market_value_eur', 'player_rating'])
    # Filter extreme outliers for plotting to make visualization clean
    clean_mv_rating = clean_mv_rating[
        (clean_mv_rating['player_rating'] <= 100) & 
        (clean_mv_rating['minutes_played'] < 5000)
    ]
    if len(clean_mv_rating) > 0:
        sns.scatterplot(data=clean_mv_rating, x="player_rating", y="market_value_eur", hue="position", alpha=0.6)
        plt.title("Player Market Value vs. Rating", fontsize=14, color="#ffffff")
        plt.xlabel("Player Rating (0 - 100)", color="#ffffff")
        plt.ylabel("Market Value (EUR)", color="#ffffff")
    else:
        plt.text(0.5, 0.5, "No Market Value or Rating Data Available", 
                 horizontalalignment='center', verticalalignment='center', fontsize=14)
        
    plt.gcf().patch.set_facecolor('#1a1a24')
    plt.gca().set_facecolor('#1e1e2d')
    plt.gca().tick_params(colors='#ffffff')
    plt.gca().xaxis.label.set_color('#ffffff')
    plt.gca().yaxis.label.set_color('#ffffff')
    plt.tight_layout()
    plt.savefig("static/plots/value_vs_rating.png", facecolor='#1a1a24')
    plt.close()

# Routes
@app.route("/")
def index():
    df = load_data()
    stats = calculate_stats(df)
    
    # Get a preview of the dataset focusing on key columns
    # We display the first 15 rows for preview
    preview_df = df[KEY_COLUMNS].head(15).copy()
    
    # Fill NaN values with a string placeholder just for HTML rendering
    preview_df = preview_df.fillna("NaN")
    
    # Convert dataframe preview to a list of dicts for Jinja loop
    preview_data = preview_df.to_dict(orient='records')
    columns = preview_df.columns.tolist()
    
    return render_template("index.html", stats=stats, preview_data=preview_data, columns=columns)

@app.route("/reset")
def reset():
    reset_dataset()
    flash("Dataset successfully reset to the raw, messy version!", "info")
    return redirect(url_for("index"))

@app.route("/clean", methods=["GET", "POST"])
def clean():
    df = load_data()
    stats = calculate_stats(df)
    
    # Default code snippets to show the user the corresponding Pandas commands
    code_snippets = {
        'duplicates': 'df.drop_duplicates(inplace=True)',
        'missing_drop': 'df.dropna(subset=["column_name"], inplace=True)',
        'missing_fill': 'df["column_name"] = df["column_name"].fillna(df["column_name"].mean())',
        'outliers_iqr': 'df = df[(df["age"] >= 15) & (df["age"] <= 45)]',
        'standardize': 'df["preferred_foot"] = df["preferred_foot"].str.capitalize().str.strip()',
    }
    
    if request.method == "POST":
        action = request.form.get("action")
        
        if action == "remove_duplicates":
            before = len(df)
            df.drop_duplicates(inplace=True)
            after = len(df)
            save_data(df)
            flash(f"Removed {before - after} duplicate rows! Code executed: {code_snippets['duplicates']}", "success")
            
        elif action == "clean_missing":
            strategy = request.form.get("strategy")
            column = request.form.get("column")
            
            if column in df.columns:
                nulls_before = df[column].isnull().sum()
                if nulls_before == 0:
                    flash(f"Column '{column}' has no missing values to clean!", "warning")
                else:
                    if strategy == "drop":
                        df.dropna(subset=[column], inplace=True)
                        code = f"df.dropna(subset=['{column}'], inplace=True)"
                        flash(f"Dropped {nulls_before} rows with missing values in '{column}'. Code: {code}", "success")
                    elif strategy == "mean":
                        mean_val = df[column].mean()
                        df[column] = df[column].fillna(mean_val)
                        code = f"df['{column}'] = df['{column}'].fillna(df['{column}'].mean())"
                        flash(f"Imputed missing values in '{column}' with mean ({mean_val:.2f}). Code: {code}", "success")
                    elif strategy == "median":
                        median_val = df[column].median()
                        df[column] = df[column].fillna(median_val)
                        code = f"df['{column}'] = df['{column}'].fillna(df['{column}'].median())"
                        flash(f"Imputed missing values in '{column}' with median ({median_val:.2f}). Code: {code}", "success")
                    elif strategy == "mode":
                        if not df[column].mode().empty:
                            mode_val = df[column].mode()[0]
                            df[column] = df[column].fillna(mode_val)
                            code = f"df['{column}'] = df['{column}'].fillna(df['{column}'].mode()[0])"
                            flash(f"Imputed missing values in '{column}' with mode ('{mode_val}'). Code: {code}", "success")
                        else:
                            flash("Could not calculate mode for column.", "danger")
                    save_data(df)
            else:
                flash("Invalid column selected.", "danger")
                
        elif action == "clean_outliers":
            column = request.form.get("column")
            if column == "age":
                before = len(df)
                # Keep ages between 15 and 45 (removes -5 and 135)
                df = df[(df['age'] >= 15) & (df['age'] <= 45)]
                save_data(df)
                after = len(df)
                code = "df = df[(df['age'] >= 15) & (df['age'] <= 45)]"
                flash(f"Removed {before - after} rows containing age outliers. Code: {code}", "success")
            elif column == "rating":
                before = len(df)
                # Keep rating <= 100
                df = df[df['player_rating'] <= 100]
                save_data(df)
                after = len(df)
                code = "df = df[df['player_rating'] <= 100]"
                flash(f"Removed {before - after} rows containing rating outliers (e.g. 999.0). Code: {code}", "success")
            elif column == "minutes_played":
                before = len(df)
                # Keep minutes <= 1000 (removes 99999)
                df = df[df['minutes_played'] <= 1000]
                save_data(df)
                after = len(df)
                code = "df = df[df['minutes_played'] <= 1000]"
                flash(f"Removed {before - after} rows containing extreme minutes played outliers. Code: {code}", "success")
            else:
                flash("Outlier cleaning not configured for this column.", "danger")
                
        elif action == "standardize_text":
            # Standardize preferred foot
            foot_changed = 0
            if 'preferred_foot' in df.columns:
                def clean_foot(val):
                    if pd.isna(val): return val
                    val_str = str(val).strip().lower()
                    if val_str in ['left', 'l', 'lefty', 'lft']: return 'Left'
                    if val_str in ['right', 'r', 'righty', 'rgt']: return 'Right'
                    return val
                
                before_foot = df['preferred_foot'].copy()
                df['preferred_foot'] = df['preferred_foot'].apply(clean_foot)
                foot_changed = (before_foot != df['preferred_foot']).sum()
                
            # Standardize position
            pos_changed = 0
            if 'position' in df.columns:
                def clean_position(val):
                    if pd.isna(val): return val
                    val_str = str(val).strip().upper()
                    if val_str in ['GK', 'GOALKEEPER']: return 'Goalkeeper'
                    if val_str in ['DF', 'DEFENDER']: return 'Defender'
                    if val_str in ['MF', 'MIDFIELDER', 'MID']: return 'Midfielder'
                    if val_str in ['FW', 'FORWARD', 'FWD']: return 'Forward'
                    return val
                
                before_pos = df['position'].copy()
                df['position'] = df['position'].apply(clean_position)
                pos_changed = (before_pos != df['position']).sum()
                
            save_data(df)
            code = (
                "df['preferred_foot'] = df['preferred_foot'].map({'l': 'Left', 'left': 'Left', ...})\n"
                "df['position'] = df['position'].map({'GK': 'Goalkeeper', 'DF': 'Defender', ...})"
            )
            flash(f"Standardized {foot_changed} entries in 'preferred_foot' and {pos_changed} entries in 'position'! Code: {code}", "success")
            
        return redirect(url_for("clean"))
        
    return render_template("clean.html", stats=stats, key_columns=KEY_COLUMNS)

@app.route("/visualize", methods=["GET", "POST"])
def visualize():
    df = load_data()
    stats = calculate_stats(df)
    
    # Generate the standard charts on current data
    generate_static_plots(df)
    
    custom_plot_url = None
    custom_error = None
    custom_code = None
    
    # Numeric columns for custom plot select dropdowns
    numeric_cols = [c for c in df.columns if df[c].dtype in [np.int64, np.float64]]
    # Keep only key numeric columns to avoid long list
    numeric_cols = [c for c in numeric_cols if c in KEY_COLUMNS]
    
    categorical_cols = ['position', 'preferred_foot', 'nationality', 'team']
    
    if request.method == "POST":
        x_var = request.form.get("x_var")
        y_var = request.form.get("y_var")
        plot_type = request.form.get("plot_type")
        
        try:
            plt.figure(figsize=(10, 5))
            sns.set_theme(style="darkgrid")
            
            # Temporary filter extreme rating/minutes outliers if present just for clean plot visual
            plot_df = df.copy()
            if 'player_rating' in plot_df.columns:
                plot_df = plot_df[plot_df['player_rating'] <= 100]
            if 'minutes_played' in plot_df.columns:
                plot_df = plot_df[plot_df['minutes_played'] <= 1000]
                
            # Handle plot types
            if plot_type == "scatter":
                sns.scatterplot(data=plot_df, x=x_var, y=y_var, hue="position" if "position" in plot_df.columns else None, alpha=0.7)
                plt.title(f"Custom Scatter Plot: {x_var} vs {y_var}", fontsize=14, color="#ffffff")
                custom_code = f"sns.scatterplot(data=df, x='{x_var}', y='{y_var}', hue='position')"
            elif plot_type == "box":
                sns.boxplot(data=plot_df, x=x_var, y=y_var, palette="Set2")
                plt.title(f"Custom Box Plot: {y_var} grouped by {x_var}", fontsize=14, color="#ffffff")
                custom_code = f"sns.boxplot(data=df, x='{x_var}', y='{y_var}')"
            elif plot_type == "bar":
                # Average of y_var grouped by x_var
                grouped = plot_df.groupby(x_var)[y_var].mean().reset_index()
                sns.barplot(data=grouped, x=x_var, y=y_var, palette="viridis")
                plt.title(f"Custom Bar Plot: Average {y_var} by {x_var}", fontsize=14, color="#ffffff")
                custom_code = f"df.groupby('{x_var}')['{y_var}'].mean().plot(kind='bar')"
            elif plot_type == "line":
                # Average sorted line plot
                grouped = plot_df.groupby(x_var)[y_var].mean().reset_index()
                sns.lineplot(data=grouped, x=x_var, y=y_var, marker="o", color="#06b6d4", linewidth=2.5)
                plt.title(f"Custom Line Plot: Mean {y_var} vs {x_var}", fontsize=14, color="#ffffff")
                custom_code = f"df.groupby('{x_var}')['{y_var}'].mean().plot(kind='line')"
                
            plt.gcf().patch.set_facecolor('#1a1a24')
            plt.gca().set_facecolor('#1e1e2d')
            plt.gca().tick_params(colors='#ffffff')
            plt.gca().xaxis.label.set_color('#ffffff')
            plt.gca().yaxis.label.set_color('#ffffff')
            plt.tight_layout()
            plt.savefig("static/plots/custom_plot.png", facecolor='#1a1a24')
            plt.close()
            
            custom_plot_url = "static/plots/custom_plot.png"
            flash("Custom plot generated successfully!", "success")
        except Exception as e:
            custom_error = str(e)
            flash(f"Error generating plot: {custom_error}", "danger")
            
    return render_template("visualize.html", 
                           stats=stats, 
                           numeric_cols=numeric_cols, 
                           categorical_cols=categorical_cols,
                           custom_plot_url=custom_plot_url,
                           custom_code=custom_code)

@app.route("/export")
def export_dataset():
    if os.path.exists(ACTIVE_FILE):
        return send_file(ACTIVE_FILE, as_attachment=True, download_name="cleaned_fifa_player_performance.csv")
    else:
        flash("No active dataset to export!", "danger")
        return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
