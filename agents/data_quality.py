import pandas as pd
class DataQuality:

    @staticmethod
    def check_quality(df):

        total_cells = df.shape[0] * df.shape[1]

        missing_values = df.isnull().sum().sum()

        duplicate_rows = df.duplicated().sum()

        missing_percent = (
            (missing_values / total_cells) * 100
            if total_cells > 0 else 0
        )

        quality_score = max(
            0,
            round(100 - missing_percent, 2)
        )

        return {
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "quality_score": quality_score,
            "column_missing": df.isnull().sum()
        }
    

def highlight_missing_values(val):

    if pd.isna(val):

        return (
            "background-color: red;"
            "color: white;"
        )

    return ""
