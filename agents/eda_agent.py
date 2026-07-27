import pandas as pd

class EDAAgent:

    @staticmethod
    def generate_summary(df):

        numeric_columns = df.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        summary = {
            "total_rows": df.shape[0],
            "total_columns": df.shape[1],
            "numeric_columns": numeric_columns,
            "statistics": df.describe()
        }

        return summary