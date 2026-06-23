# FIFA 2026 Player Performance: Data Cleaning & Visualization Studio

Welcome! This is an interactive educational project designed for **beginners** to learn data preprocessing, quality diagnostics, visualization, and storytelling using Python (Pandas, Matplotlib, Seaborn) and a clean, modern web interface.

The project uses the actual **FIFA World Cup 2026 Player Performance Dataset** downloaded directly from Kaggle. To help you learn, we sample the data and inject realistic "dirty data" (duplicates, null values, outliers, and text typos) so that you can practice cleaning it programmatically.

---

## 📁 Project Structure

*   `requirements.txt` - Python package dependencies.
*   `download_dataset.py` - Downloads the raw player dataset from Kaggle using `kagglehub`.
*   `inject_noise.py` - Samples 5,000 players and programmatically injects duplicates, missing values, outliers, and text inconsistencies.
*   `clean_data_cli.py` - **Educational CLI script** demonstrating step-by-step cleaning using pure Pandas code with descriptive terminal outputs.
*   `app.py` - Flask web server that handles data states, processes cleaning forms, and renders visualizations.
*   `templates/` - HTML structure templates (Dashboard, Cleaning, Visualizations). *Strictly 100% JavaScript-free, using only HTML & CSS.*
*   `static/` - Static assets including `style.css` (Glassmorphic dark design) and generated Seaborn plots.

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
Make sure you have Python installed, then install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Download and Set Up the Dataset
Run the downloader to retrieve the raw FIFA dataset:
```bash
python download_dataset.py
```
This downloads the dataset from Kaggle and copies it to your workspace as `raw_fifa_data.csv`.

Next, run the noise injector to create the messy dataset:
```bash
python inject_noise.py
```
This samples the data and creates `messy_fifa_data.csv` containing duplicates, missing metrics, and extreme outliers.

---

## 🧹 How to Clean the Data

You can clean this dataset in two ways:

### Method A: Command Line Interface (CLI)
For a pure coding approach, run the educational CLI script:
```bash
python clean_data_cli.py
```
This script loads the messy data, cleans it step-by-step using Pandas, prints details of each operation, and saves the result as `cleaned_fifa_data_cli.csv`.

### Method B: Web Application (HTML & CSS Dashboard)
For an interactive, visual approach, start the Flask web server:
```bash
python app.py
```
1.  Open your browser and navigate to: `http://127.0.0.1:5000`
2.  **Dashboard Page**: Check the "Data Health Score" and see the highlighted red cells indicating missing (`NaN`) or outlier values in the database table preview.
3.  **Clean Data Page**: Interact with the forms to remove duplicates, impute null values (e.g. using Mean or Mode), filter outliers, and standardize text labels. *Notice the Pandas code shown inside the dark panels for each action.*
4.  **Visualizations Page**: View live-updating distributions and scatter charts, and build custom plots by selecting variables from the dropdowns!
5.  **Reset**: If you want to practice again, click the **Reset Dataset** button in the header to reload the messy data.

---

## 💡 Key Data Preprocessing Concepts Taught

### 1. Handling Duplicates
Multiple identical rows distort stats. We drop duplicates using Pandas:
```python
df.drop_duplicates(inplace=True)
```

### 2. Imputing Missing Values (NaN)
*   **Mean Imputation**: Fill missing numeric values with the column average (e.g. Player Valuation).
*   **Median Imputation**: Fill with the middle value. Best for values with outliers (e.g. Player Age) since the median isn't pulled by extremes.
*   **Mode Imputation**: Fill with the most frequent value. Best for categorical data (e.g. Position, Preferred Foot).
```python
df['age'] = df['age'].fillna(df['age'].median())
```

### 3. Cleaning Outliers
Outliers are extreme errors (e.g. player age = -5 or 135). We filter them out using boolean expressions:
```python
df = df[(df['age'] >= 15) & (df['age'] <= 45)]
```

### 4. Text Standardization
Fixing inconsistent categorical names (e.g. merging `gk`, `GK`, `GOALKEEPER` into `Goalkeeper`) ensures graphs group items correctly:
```python
df['position'] = df['position'].replace({'GK': 'Goalkeeper', 'gk': 'Goalkeeper'})
```
