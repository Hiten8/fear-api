from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Load model
classifier = pipeline(
    "text-classification",
    model="HJCreates/fear-appeal-roberta",
    top_k=None
)

THRESHOLD = 0.3

class InputText(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Fear Detection API is running"}

@app.post("/predict")
def predict(data: InputText):
    result = classifier(data.text)

    scores = {item['label']: item['score'] for item in result[0]}
    #scores = {item['label']: item['score'] for item in result[0]}
    print("Scores:", scores)
    fear_score = scores.get("FEAR", 0)

    if fear_score >= THRESHOLD:
        prediction = "FEAR"
        confidence = fear_score
    else:
        prediction = "NON_FEAR"
        confidence = 1 - fear_score

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4)
    }