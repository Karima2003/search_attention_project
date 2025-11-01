import json
import torch
from torch.utils.data import DataLoader, Dataset
from encoder import TextEncoder
from attention import CustomAttention
import os
import numpy as np
import matplotlib.pyplot as plt

class TestDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        return item["query"], item["candidates"]

def load_test_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

class BiEncoderWithAttention(torch.nn.Module):
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.encoder = TextEncoder()
        self.attention = CustomAttention(hidden_dim)
    def forward(self, query_texts, candidate_texts):
        q_emb = self.encoder(query_texts)
        c_emb = [self.encoder([c]) for c in candidate_texts]
        scores = []
        attn_maps = []
        for ce in c_emb:
            score, attn = self.attention(q_emb, ce)
            scores.append(score.mean().item())
            attn_maps.append(attn.detach().cpu().numpy())
        return scores, attn_maps

def mean_reciprocal_rank(ranked_lists, golds):
    mrr = 0.0
    for ranked, gold in zip(ranked_lists, golds):
        for idx, doc in enumerate(ranked, start=1):
            if doc in gold:
                mrr += 1.0 / idx
                break
    return mrr / len(ranked_lists)

def recall_at_k(ranked_lists, golds, k=5):
    rec = 0.0
    for ranked, gold in zip(ranked_lists, golds):
        if any(doc in gold for doc in ranked[:k]):
            rec += 1.0
    return rec / len(ranked_lists)

def main():
    test_path = os.path.join("data", "test_data.json")
    test_data = load_test_data(test_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiEncoderWithAttention()
    model.load_state_dict(torch.load("saved_models/attention_model.pt", map_location=device))
    model.to(device)
    model.eval()

    ranked_lists = []
    golds = []

    os.makedirs("attention_viz", exist_ok=True)

    for i, item in enumerate(test_data):
        query = item["query"]
        candidates = item["candidates"]
        scores, attn_maps = model([query], candidates)
        ranked_idx = np.argsort(scores)[::-1]
        ranked_docs = [candidates[idx] for idx in ranked_idx]
        ranked_lists.append(ranked_docs)
        # pour le test, on prend le premier candidat comme gold (ou adaptez selon vos données)
        golds.append({candidates[0]})

        # Sauvegarde de la première matrice d'attention
        if i < 3:
            attn = attn_maps[ranked_idx[0]]
            plt.figure(figsize=(6,4))
            plt.imshow(attn[0], aspect='auto')
            plt.title(f"Query: {query}\nTop doc: {ranked_docs[0][:60]}...")
            plt.savefig(f"attention_viz/att_{i+1}.png")
            plt.close()

    print("MRR:", mean_reciprocal_rank(ranked_lists, golds))
    print("Recall@1:", recall_at_k(ranked_lists, golds, k=1))
    print("Recall@5:", recall_at_k(ranked_lists, golds, k=5))
    print("Recall@10:", recall_at_k(ranked_lists, golds, k=10))
    print("✅ Visualisations d'attention sauvegardées dans le dossier attention_viz/")

if __name__ == "__main__":
    main()
