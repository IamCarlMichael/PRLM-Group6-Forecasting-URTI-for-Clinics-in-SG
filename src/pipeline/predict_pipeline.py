import os
import sys

import pandas as pd

from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            return preds

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    def __init__(
        self,
        clinic_id: str,
        region: str,
        week_of_year: int,
        temperature: float,
        humidity: float,
        rainfall: float,
        psi: int,
        school_holiday: str,
        prev_week_cases: int,
    ):
        self.clinic_id = clinic_id
        self.region = region
        self.week_of_year = week_of_year
        self.temperature = temperature
        self.humidity = humidity
        self.rainfall = rainfall
        self.psi = psi
        self.school_holiday = school_holiday
        self.prev_week_cases = prev_week_cases

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "clinic_id": [self.clinic_id],
                "region": [self.region],
                "week_of_year": [self.week_of_year],
                "temperature": [self.temperature],
                "humidity": [self.humidity],
                "rainfall": [self.rainfall],
                "psi": [self.psi],
                "school_holiday": [self.school_holiday],
                "prev_week_cases": [self.prev_week_cases],
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)
