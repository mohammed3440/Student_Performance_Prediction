
import streamlit as st
import joblib
import config
import matplotlib.pyplot as plt
import seaborn as sns

from model import predict_grade
from data_processing import load_data, clean_data


st.set_page_config(
    page_title="Student Success Predictor",
    
    layout="wide"
)


@st.cache_resource
def load_model():
    """Load the saved machine learning model."""
    return joblib.load(config.MODEL_PATH)


try:
    model = load_model()
except Exception:
    st.error("Unable to load the trained model.")
    st.stop()


def display_analysis():
    """Display dataset statistics and visualizations."""
    st.divider()
    st.header("Data Analysis")

    df = load_data()
    df = clean_data(df)

    features = config.FEATURES + [config.TARGET]

    # Dataset statistics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))
    col2.metric("Selected AI Features", len(config.FEATURES))
    col3.metric(
        "Average Final Grade",
        round(df[config.TARGET].mean(), 2)
    )

    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df[features].head(10))

    # Chart 1: Grade distribution
    st.subheader("Final Grade Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df[config.TARGET], bins=20, ax=ax)

    ax.set_xlabel("Final Grade")
    ax.set_ylabel("Number of Students")

    st.pyplot(fig)
    plt.close(fig)

    col1, col2 = st.columns(2)

    # Chart 2: Average grade by study time
    with col1:
        st.subheader("Average Grade by Study Time")

        fig, ax = plt.subplots(figsize=(7, 5))

        df.groupby("studytime")[config.TARGET].mean().plot(
            kind="bar", ax=ax
        )

        ax.set_xlabel("Study Time Category")
        ax.set_ylabel("Average Final Grade")
        ax.set_ylim(config.MIN_GRADE, config.MAX_GRADE)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Chart 3: Correlation heatmap
    with col2:
        st.subheader("Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            df[features].corr(),
            annot=True,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            ax=ax
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# Application title
st.title("Student Success Predictor")

st.subheader("AI-Based Student Performance Prediction")

st.write(
    "This application uses machine learning to predict "
    "students' final grades based on academic information."
)

st.divider()
st.header("Enter Student Information")


# Student input fields
studytime = st.selectbox(
    "Weekly Study Time",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "Less than 2 hours",
        2: "2-5 hours",
        3: "5-10 hours",
        4: "More than 10 hours"
    }[x]
)

failures = st.number_input(
    "Previous Failures",
    min_value=0,
    max_value=3,
    step=1
)

absences = st.number_input(
    "Number of Absences",
    min_value=0,
    step=1
)

G1 = st.slider(
    "First Period Grade (G1)",
    config.MIN_GRADE,
    config.MAX_GRADE,
    14
)

G2 = st.slider(
    "Second Period Grade (G2)",
    config.MIN_GRADE,
    config.MAX_GRADE,
    16
)


# Prediction button
if st.button("Predict Final Grade"):
    try:
        predicted_grade = predict_grade(
            model, studytime, failures, absences, G1, G2
        )

        predicted_grade = max(
            config.MIN_GRADE,
            min(config.MAX_GRADE, predicted_grade)
        )

        st.success("Prediction completed successfully!")

        st.metric(
            "Predicted Final Grade",
            f"{predicted_grade:.2f} / 20"
        )

        st.caption("This is an estimate, not a guaranteed result.")

    except Exception:
        st.error("Prediction failed. Please check your inputs.")

    else:
        try:
            display_analysis()
        except Exception:
            st.error("Unable to display the data analysis.")
