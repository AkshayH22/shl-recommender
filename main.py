from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import agent

app = FastAPI(title="SHL Assessment Recommender")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(request: ChatRequest):
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    
    reply, recommendations, end_of_conversation = agent.respond(messages)
    
    return {
        "reply": reply,
        "recommendations": recommendations,
        "end_of_conversation": end_of_conversation
    }