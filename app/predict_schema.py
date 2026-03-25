from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str

class IntentPrediction(BaseModel):
    intent: str
    confidence: float
    response: str
