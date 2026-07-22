import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from config import EDUCATION_MAPPING, TARGET, NUMERICAL_FEATURES, NOMINAL_FEATURES, ORDINAL_FEATURES, EDUCATION_ORDER


def load_data(path):
    """
    This Function is used to Load Dataset.
    It Returns the Loaded Dataset
    """
    df = pd.read_csv(path)
    return df

def remove_duplicates(df):
    """
    Removes Completely duplicate rows from the dataset.
    """
    df_copy = df.copy()
    df_copy = df_copy.dropna(subset=["Salary"])
    df_copy = df_copy.drop_duplicates().reset_index(drop=True)
    return df_copy

def mapping_education(df):
    """
    Map the Double Educations
    """
    df_copy = df.copy()
    if "Education Level" in df_copy.columns:
        df_copy["Education Level"] = df_copy["Education Level"].replace(EDUCATION_MAPPING)
    return df_copy

def split_features_target(df):
    """
    This Function Split the Dataset with Features (X) and Target (y)
    It will Return the Saparated Features and Target X & y respectively.
    """
    df_copy = df.copy()
    if TARGET in df_copy.columns:
        X = df_copy.drop(columns=[TARGET])
        y = df_copy[TARGET]
    else:
        X = df_copy
        y = None

    return X, y

def group_job_titles(df: pd.DataFrame, threshold: int = 10) -> pd.DataFrame:
    """
    Groups low-frequency job titles into 'Other' to prevent feature explosion.
    """
    df_copy = df.copy()
    if "Job Title" in df_copy.columns:
        counts = df_copy['Job Title'].value_counts()
        common_titles = counts[counts >= threshold].index
        df_copy["Job Title"] = df_copy["Job Title"].where(
            df_copy["Job Title"].isin(common_titles), "Other"
        )
    return df_copy

def build_preprocessor():
    """
    Creates a modular ColumnTransformer for preprocessing numerical and categorical data.
    """
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='median')),
        ("scaler", StandardScaler())
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='most_frequent')),
        ("ordinal_encoder", OrdinalEncoder(categories=EDUCATION_ORDER, handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='most_frequent')),
        ("encoder", OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, NUMERICAL_FEATURES),
        ("ord", ordinal_pipeline, ORDINAL_FEATURES),
        ("nom", nominal_pipeline, NOMINAL_FEATURES)
    ], remainder="drop")

    return preprocessor