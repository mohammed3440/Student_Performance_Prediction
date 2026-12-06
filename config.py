# File paths
RAW_DATA_PATH = "data/student-mat.csv"
PROCESSED_DATA_PATH = "data/processed_students.csv"
MODEL_PATH = "models/student_model.pkl"

# Dataset settings
FEATURES = ["studytime", "failures", "absences", "G1", "G2"]
TARGET = "G3"

# Model settings
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100
CV_FOLDS = 5

# Grade limits
MIN_GRADE = 0
MAX_GRADE = 20