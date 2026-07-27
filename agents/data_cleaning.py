import pandas as pd

class DataCleaning:

    @staticmethod
    def clean_data(df):

        cleaned_df = df.copy()

        # Remove duplicates
        cleaned_df = cleaned_df.drop_duplicates()

        # Fill missing values
        for col in cleaned_df.columns:

            if cleaned_df[col].dtype in [
                "int64",
                "float64"
            ]:

                cleaned_df[col] = cleaned_df[col].fillna(
                    cleaned_df[col].mean()
                )

            else:

                mode_value = cleaned_df[col].mode()

                if not mode_value.empty:
                    cleaned_df[col] = cleaned_df[col].fillna(
                        mode_value[0]
                    )

        return cleaned_df