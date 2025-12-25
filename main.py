from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import uuid
import numpy as np
import pandas as pd
import torch

from predict import full_diagnosis, search_disease  # import functions

# ----------------------------
# FASTAPI SETUP
# ----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Allow all frontend origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# LOAD BERT MODEL + EMBEDDINGS FOR SEARCH FEATURE
# ----------------------------
print("Loading BERT model & embeddings...")

df = pd.read_csv("symptoms_clean.csv")  # your cleaned symptoms dataset
disease_embeddings = np.load("disease_embeddings.npy", allow_pickle=True)

from transformers import AutoTokenizer, AutoModel

bert_tokenizer = AutoTokenizer.from_pretrained("bert_model")
bert_model = AutoModel.from_pretrained("bert_model")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model = bert_model.to(device)
bert_model.eval()

print("BERT search system loaded.")


# ----------------------------
# ROUTES
# ----------------------------

@app.get("/")
def home():
    return {"message": "PlantDocBot API is running"}


# 1️⃣ IMAGE PREDICTION ENDPOINT (CNN + BERT)
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_name = f"temp_{uuid.uuid4()}.jpg"

    with open(temp_name, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = full_diagnosis(temp_name)
    return result


# 2️⃣ TEXT SEARCH ENDPOINT (BERT SEARCH)
@app.post("/search")
async def search_endpoint(query: str):
    result = search_disease(
        query=query,
        df=df,
        embeddings=disease_embeddings,
        tokenizer=bert_tokenizer,
        model=bert_model,
        device=device
    )
    return result
