import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import pandas as pd
import numpy as np
import json
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity


# ========= LOAD CNN MODEL =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = 42

cnn_model = models.mobilenet_v2(pretrained=False)
cnn_model.classifier[1] = nn.Linear(cnn_model.classifier[1].in_features, num_classes)
cnn_model.load_state_dict(torch.load("plant_cnn_model.pth", map_location=device))
cnn_model = cnn_model.to(device)
cnn_model.eval()


# ========= LOAD CLASS → DISEASE MAPPING =========
with open("class_to_disease.json", "r") as f:
    class_to_disease = json.load(f)


# ========= LOAD SYMPTOMS CSV =========
df = pd.read_csv("symptoms_clean.csv")


# ========= LOAD BERT MODEL =========
bert_folder = "./bert_model"
bert_tokenizer = AutoTokenizer.from_pretrained(bert_folder)
bert_model = AutoModel.from_pretrained(bert_folder).to(device)
bert_model.eval()


# ========= LOAD EMBEDDINGS =========
disease_embeddings = np.load("disease_embeddings.npy")


# ========= IMAGE TRANSFORMS =========
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


# ========= CLEAN TEXT =========
def clean_text(name: str):
    name = name.replace("__", " ").replace("_", " ").title()
    parts = name.split()
    clean_parts = list(dict.fromkeys(parts))  # remove duplicates
    return " ".join(clean_parts)


# ========= BERT SIMILARITY SEARCH =========
def recommend_info(query_disease, df, embeddings, k=5):
    row = df[df["Disease Name"] == query_disease]

    if len(row) == 0:
        return []

    combined = row["combined_text"].values[0]

    enc = bert_tokenizer([combined], padding=True, truncation=True, return_tensors="pt").to(device)

    with torch.no_grad():
        out = bert_model(**enc)

        token_embeddings = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()

        summed = (token_embeddings * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-9)
        emb = (summed / counts).cpu().numpy()

    sims = cosine_similarity(emb, embeddings)[0]
    idx = sims.argsort()[::-1][:k]

    return df.iloc[idx].to_dict(orient="records")


# ========= CNN PREDICT =========
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = val_test_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = cnn_model(img)
        preds = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(preds, 1)
        conf = float(conf.item())

    raw_class = list(class_to_disease.keys())[pred.item()]
    clean_class = clean_text(raw_class)

    disease_raw = class_to_disease.get(raw_class, "Unknown")
    disease_clean = clean_text(disease_raw)

    return clean_class, disease_clean, conf


# ========= DISEASE SEARCH (USER TYPES NAME/SYMPTOMS) =========
def search_disease(query, df, embeddings, tokenizer, model, device):
    enc = tokenizer([query], padding=True, truncation=True, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model(**enc)

        token_embeddings = out.last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).float()

        summed = (token_embeddings * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-9)

        query_emb = (summed / counts).cpu().numpy()

    sims = cosine_similarity(query_emb, embeddings)[0]
    top_idx = sims.argsort()[-5:][::-1]

    return {
        "query": query,
        "results": df.iloc[top_idx].to_dict(orient="records"),
        "similarity_scores": sims[top_idx].tolist()
    }


# ========= FULL DIAGNOSIS (MAIN PIPELINE) =========
def full_diagnosis(image_path):

    class_name, disease_name, confidence = predict_image(image_path)

    row = df[df["Disease Name"] == disease_name]

    if len(row) > 0:
        d = row.iloc[0]
        details = {
            "Disease Name": d.get("Disease Name", disease_name),
            "Cause": d.get("Caused By", d.get("Cause", "Not available")),
            "Symptoms": d.get("Symptoms", "Not available"),
            "Prevention": d.get("Prevention", "Not available"),
            "Treatment": d.get("Treatment", "Not available")
        }
    else:
        details = {
            "Disease Name": disease_name,
            "Cause": "Not available",
            "Symptoms": "Not available",
            "Prevention": "Not available",
            "Treatment": "Not available"
        }

    similar = recommend_info(disease_name, df, disease_embeddings, k=5)

    return {
        "class_name": class_name,
        "disease": disease_name,
        "confidence": confidence,
        "details": details,
        "similar_diseases": similar
    }
