import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from attention import CustomAttention
from encoder import TextEncoder
from sklearn.model_selection import train_test_split
import numpy as np
import random
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed()

class QueryDocDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        item = self.pairs[idx]
        return item["query"], item["pos"], item["neg"]

def load_pairs_from_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def build_pairs_from_labeled(pairs):
    query_texts = []
    pos_docs = []
    neg_docs = []
    for p in pairs:
        query_texts.append(p["query"])
        pos_docs.append(p["pos"])
        neg_docs.append(p["neg"])
    return query_texts, pos_docs, neg_docs

class BiEncoderWithAttention(nn.Module):
    def __init__(self, model_name="bert-base-uncased", hidden_dim=768):
        super().__init__()
        self.encoder = TextEncoder(model_name)
        self.attention = CustomAttention(hidden_dim)
    def forward(self, query, pos_doc, neg_doc):
        q_emb = self.encoder(query)
        pos_emb = self.encoder(pos_doc)
        neg_emb = self.encoder(neg_doc)
        pos_score, _ = self.attention(q_emb, pos_emb)
        neg_score, _ = self.attention(q_emb, neg_emb)
        return pos_score, neg_score

def contrastive_loss(pos_score, neg_score, margin=0.2):
    loss = torch.clamp(margin - pos_score + neg_score, min=0)
    return loss.mean()

def train(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    for queries, pos_docs, neg_docs in dataloader:
        queries = list(queries)
        pos_docs = list(pos_docs)
        neg_docs = list(neg_docs)
        optimizer.zero_grad()
        pos_score, neg_score = model(queries, pos_docs, neg_docs)
        loss = contrastive_loss(pos_score, neg_score)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def main():
    data_path = os.path.join("data", "train_data.json")
    pairs = load_pairs_from_json(data_path)
    train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
    train_dataset = QueryDocDataset(train_pairs)
    val_dataset = QueryDocDataset(val_pairs)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiEncoderWithAttention()
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=2e-5)
    n_epochs = 3
    for epoch in range(n_epochs):
        loss = train(model, train_loader, optimizer, device)
        print(f"Epoch {epoch+1}/{n_epochs} - Loss: {loss:.4f}")
    os.makedirs("saved_models", exist_ok=True)
    torch.save(model.state_dict(), "saved_models/attention_model.pt")
    print("✅ Modèle sauvegardé dans saved_models/attention_model.pt")

if __name__ == "__main__":
    main()
