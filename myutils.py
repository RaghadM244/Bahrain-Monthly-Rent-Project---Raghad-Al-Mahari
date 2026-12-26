import numpy as np
import pandas as pd


def evaluate_skewness(dataframe, exclude=None):
    """Summarize numeric skewness and suggest transformations."""
    exclude = [] if exclude is None else list(exclude)
    numeric_cols = dataframe.select_dtypes(include=np.number).columns
    numeric_cols = [column for column in numeric_cols if column not in exclude]

    results = []
    for column in numeric_cols:
        skew_value = dataframe[column].skew()
        minimum = dataframe[column].min()

        if skew_value > 0.5:
            skew_type = "Right-Skewed"
        elif skew_value < -0.5:
            skew_type = "Left-Skewed"
        else:
            skew_type = "Symmetrical"

        if skew_type == "Symmetrical":
            recommendation = "None needed"
        elif minimum > 0:
            recommendation = "Log, Box-Cox, or Yeo-Johnson"
        else:
            recommendation = "Yeo-Johnson"

        results.append(
            [column, skew_type, skew_value, recommendation]
        )

    return pd.DataFrame(
        results,
        columns=["Feature", "Skewness Type", "Skewness Value", "Recommendation"],
    )
