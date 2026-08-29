from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("model_pickle")


class HouseData(BaseModel):
    area: float
    bedrooms: int
    age: int


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is running"
    }


@app.post("/predict")
def predict(data: HouseData):

    prediction = model.predict([
        [data.area, data.bedrooms, data.age]
    ])

    return {
        "area": data.area,
        "bedrooms": data.bedrooms,
        "age": data.age,
        "predicted_price": float(prediction[0])
    }