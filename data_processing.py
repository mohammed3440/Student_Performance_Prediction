import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import config
from logger import logger

def load_data():
    """Load the original student dataset."""
    try:
        df = pd.read_csv(config.RAW_DATA_PATH, sep=";")

        logger.info("Original dataset loaded successfully.")

        return df

    except FileNotFoundError:
        logger.error("Original dataset file not found.")
        raise FileNotFoundError("Original dataset file not found.")

    except pd.errors.EmptyDataError:
        logger.error("The dataset is empty.")
        raise ValueError("The dataset is empty.")

def validate_data(df):
    """Check dataset structure, missing values and duplicates."""
    print("Dataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:", df.isnull().sum().sum())

    print("Duplicate rows:", df.duplicated().sum())


def clean_data(df):
    """Remove duplicate, missing and invalid records."""
    original_rows = len(df)

    df = df.drop_duplicates()
    df = df.dropna()

    for column in ["G1", "G2", "G3"]:
        df = df[df[column].between(0, 20)]

    df = df[df["absences"] >= 0]

    print("\nData Cleaning Results:")
    print("Original rows:", original_rows)
    print("Rows after cleaning:", len(df))
    print("Removed rows:", original_rows - len(df))
    logger.info("Data cleaning completed successfully.")
    return df

def explore_data(df):
    """Analyze statistics and relationships between features."""
    features = ["studytime", "failures", "absences", 
                "G1", "G2", "G3"]

    print("\nStatistical Summary:")
    print(df[features].describe())

    print("\nAverage Final Grade:")
    print(df["G3"].mean())

    print("\nAverage Grade by Study Time:")
    print(df.groupby("studytime")["G3"].mean())

    print("\nCorrelation with Final Grade:")
    print(df[features].corr()["G3"].sort_values(ascending=False))
    logger.info("Processed dataset exported successfully.")

def visualize_data(df):
    """Generate charts for student performance analysis."""
    # Chart 1: Final grade distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["G3"], bins=20)
    plt.title("Final Grade Distribution")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")
    plt.show()

    # Chart 2: Average grade by study time
    plt.figure(figsize=(8, 5))
    df.groupby("studytime")["G3"].mean().plot(kind="bar")
    plt.title("Average Final Grade by Study Time")
    plt.xlabel("Study Time Category")
    plt.ylabel("Average Final Grade")
    plt.tight_layout()
    plt.show()

    # Chart 3: Correlation heatmap
    features = ["studytime", "failures", "absences",
                "G1", "G2", "G3"]

    plt.figure(figsize=(8, 6))
    sns.heatmap(df[features].corr(), annot=True,
                cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

def transform_data(df):
    """Separate input features and the target variable."""
    X = df[config.FEATURES]
    y = df[config.TARGET]

    print("\nData Transformation Results:")
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y

def export_data(X, y):
    """Save the processed dataset as a CSV file."""
    processed_df = X.copy()
    processed_df[config.TARGET] = y

    processed_df.to_csv(
        config.PROCESSED_DATA_PATH, index=False
    )

    print("\nData Export Results:")
    print("Processed data exported successfully.")

def summarize_data(df, X, y):
    """Display a summary of the processed dataset."""
    print("\n===== Data Processing Summary =====")
    print("Total student records:", len(df))
    print("Original dataset columns:", df.shape[1])
    print("Selected features:", X.columns.tolist())
    print("Number of features:", X.shape[1])
    print("Target variable:", y.name)
    print("Average final grade:", round(y.mean(), 2))
    print("Minimum final grade:", y.min())
    print("Maximum final grade:", y.max())
    print("===================================")

if __name__ == "__main__":
    df = load_data()
    validate_data(df)
    df = clean_data(df)
    explore_data(df)
    visualize_data(df)
    X, y = transform_data(df)
    export_data(X, y)
    summarize_data(df, X, y)