import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sentence_transformers import SentenceTransformer, evaluation
from tqdm import tqdm
import random

# CONFIG
TRAIN_CSV = "dataset/train_set.csv"
VAL_CSV = "dataset/val_set.csv"
TEST_CSV = "dataset/test_set.csv"
SAVE_PATH = "memory/hate_embedder_v5"

BATCH_SIZE = 64
EPOCHS = 5
LR = 2e-5
TEMPERATURE = 0.2
DEVICE = "cuda:0"
CACHE_FOLDER = "./cache"

# SUPERVISED CONTRASTIVE LOSS
class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        
        # Normalize
        features = F.normalize(features, p=2, dim=1)
        
        # Similarity matrix
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # Mask for positives (same class, not self)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = torch.ones_like(mask).fill_diagonal_(0)
        mask = mask * logits_mask
        
        # Check if any positive pairs exist
        if mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Numerical stability
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()
        
        # Exp and log prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        
        # Mean log prob over positives
        mask_sum = mask.sum(1)
        # Only compute loss for samples that have positive pairs
        valid_mask = mask_sum > 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask_sum + 1e-12)
        loss = -mean_log_prob_pos[valid_mask].mean()
        
        return loss

# DATASET
class ContrastiveDataset(Dataset):
    def __init__(self, texts, labels, label_to_idx):
        self.texts = texts
        self.labels = [label_to_idx[label] for label in labels]
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

# MODEL WRAPPER WITH PROPER GRADIENT FLOW
class ContrastiveModel(nn.Module):
    def __init__(self, base_model_name, cache_folder, device):
        super().__init__()
        self.sentence_transformer = SentenceTransformer(base_model_name, cache_folder=cache_folder, device=device)
        # Get the underlying transformer
        self.transformer = self.sentence_transformer[0].auto_model
        self.device = device
        
    def forward(self, texts):
        # Tokenize
        encoded = self.sentence_transformer.tokenize(texts)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        
        # Forward through transformer
        output = self.transformer(**encoded)
        
        # Mean pooling
        token_embeddings = output.last_hidden_state
        attention_mask = encoded['attention_mask']
        
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        embeddings = sum_embeddings / sum_mask
        
        return embeddings
    
    def save_model(self, path):
        """Save the underlying SentenceTransformer"""
        self.sentence_transformer.save(path)
    
    def get_sentence_transformer(self):
        """Return the SentenceTransformer for evaluation"""
        return self.sentence_transformer

# TRAINING
def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for texts, labels in pbar:
        labels = torch.LongTensor(labels).to(device)
        
        # Forward
        embeddings = model(texts)
        loss = criterion(embeddings, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)

# EVALUATION - FIXED
def evaluate_model(sentence_transformer, val_df):
    """Evaluate using retrieval metrics - FIXED VERSION"""
    queries = {}
    corpus = {}
    relevant_docs = {}
    
    # Build corpus ONCE outside the loop
    for doc_idx, doc_row in val_df.iterrows():
        doc_id = f"doc_{doc_idx}"
        corpus[doc_id] = doc_row['hs_text']
    
    # Build queries and relevant docs
    for idx, row in val_df.iterrows():
        query_id = f"q_{idx}"
        queries[query_id] = row['hs_text']
        relevant_docs[query_id] = set()
        
        # Find all documents with same label (excluding self)
        for doc_idx, doc_row in val_df.iterrows():
            if doc_idx == idx:
                continue
            
            if doc_row['hs_type'] == row['hs_type']:
                doc_id = f"doc_{doc_idx}"
                relevant_docs[query_id].add(doc_id)
    
    # Filter out queries with no relevant docs
    queries_filtered = {qid: q for qid, q in queries.items() if len(relevant_docs[qid]) > 0}
    relevant_docs_filtered = {qid: docs for qid, docs in relevant_docs.items() if len(docs) > 0}
    
    if len(queries_filtered) == 0:
        print("Warning: No valid queries found!")
        return {'cos_sim': {'map@10': 0.0}}
    
    evaluator = evaluation.InformationRetrievalEvaluator(
        queries=queries_filtered,
        corpus=corpus,
        relevant_docs=relevant_docs_filtered,
        show_progress_bar=False
    )
    
    results = evaluator(sentence_transformer)
    return results

def compute_top1_accuracy(model_st, test_df):
    """Compute top-1 accuracy: nearest neighbor has same label"""
    texts = test_df['hs_text'].tolist()
    labels = test_df['hs_type'].tolist()
    
    # Encode
    embeddings = model_st.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    embeddings = F.normalize(embeddings, p=2, dim=1)
    
    # Similarity matrix
    sim_matrix = (embeddings @ embeddings.T).cpu().numpy()
    
    # For each query, find nearest neighbor (excluding self)
    correct = 0
    for i in range(len(test_df)):
        # Set self-similarity to -inf
        sim_matrix[i, i] = -np.inf
        
        # Find nearest neighbor
        nearest_idx = np.argmax(sim_matrix[i])
        
        # Check if same label
        if labels[i] == labels[nearest_idx]:
            correct += 1
    
    accuracy = correct / len(test_df)
    return accuracy

def compute_separation(model_st, test_df):
    """Compute intra vs inter class similarity"""
    texts = test_df['hs_text'].tolist()
    labels = test_df['hs_type'].tolist()
    
    embeddings = model_st.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    embeddings = F.normalize(embeddings, p=2, dim=1)
    
    sim_matrix = (embeddings @ embeddings.T).cpu().numpy()
    
    intra_sims = []
    for hs_type in test_df['hs_type'].unique():
        indices = test_df[test_df['hs_type'] == hs_type].index.tolist()
        if len(indices) < 2:
            continue
        
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                intra_sims.append(sim_matrix[indices[i], indices[j]])
    
    inter_sims = []
    for i in range(len(test_df)):
        for j in range(i + 1, len(test_df)):
            if labels[i] != labels[j]:
                inter_sims.append(sim_matrix[i, j])
    
    return {
        'intra_mean': np.mean(intra_sims),
        'inter_mean': np.mean(inter_sims),
        'separation': np.mean(intra_sims) - np.mean(inter_sims)
    }

# MAIN
def main():
    print("="*60)
    print("SUPERVISED CONTRASTIVE LEARNING")
    print("="*60)
    
    # Load data
    print("\nLoading datasets...")
    df_train = pd.read_csv(TRAIN_CSV)
    df_val = pd.read_csv(VAL_CSV)
    df_test = pd.read_csv(TEST_CSV)
    
    print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    print(f"\nClass distribution:")
    print(df_train['hs_type'].value_counts())
    
    # Label mapping
    all_labels = sorted(df_train['hs_type'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(all_labels)}
    print(f"\nLabel mapping: {label_to_idx}")
    
    # Dataset
    train_dataset = ContrastiveDataset(
        df_train['hs_text'].tolist(),
        df_train['hs_type'].tolist(),
        label_to_idx
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True
    )
    
    # Model
    print(f"\nInitializing model...")
    model = ContrastiveModel(
        'sentence-transformers/all-mpnet-base-v2',
        CACHE_FOLDER,
        DEVICE
    ).to(DEVICE)
    
    criterion = SupervisedContrastiveLoss(temperature=TEMPERATURE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS * len(train_loader)
    )
    
    # Training
    print(f"\nTraining for {EPOCHS} epochs...")
    print(f"Batch size: {BATCH_SIZE}, Temperature: {TEMPERATURE}")
    print("="*60)
    
    best_top1 = 0.0
    best_epoch = 0
    
    for epoch in range(1, EPOCHS + 1):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE, epoch)
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            sentence_transformer = model.get_sentence_transformer()
            val_top1 = compute_top1_accuracy(sentence_transformer, df_val)
        
        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Top-1 Acc: {val_top1:.4f}")
        
        # Save best
        if val_top1 > best_top1:
            best_top1 = val_top1
            best_epoch = epoch
            print(f"  ✓ New best! Saving...")
            model.save_model(SAVE_PATH)
        
        scheduler.step()
    
    print("\n" + "="*60)
    print(f"Training complete! Best Top-1 Acc: {best_top1:.4f} at epoch {best_epoch}")
    print("="*60)
    
    # Final evaluation
    print("\nEvaluating on test set...")
    best_model = SentenceTransformer(SAVE_PATH, device=DEVICE)
    
    test_results = evaluate_model(best_model, df_test)
    test_map = test_results.get('cos_sim', {}).get('map@10', 0.0)
    test_top1 = compute_top1_accuracy(best_model, df_test)
    
    print(f"\nTest Results:")
    print(f"  MAP@10: {test_map:.4f}")
    print(f"  Top-1 Accuracy: {test_top1:.4f}")
    
    sep_metrics = compute_separation(best_model, df_test)
    print(f"\nSeparation:")
    print(f"  Intra-class: {sep_metrics['intra_mean']:.4f}")
    print(f"  Inter-class: {sep_metrics['inter_mean']:.4f}")
    print(f"  Margin: {sep_metrics['separation']:.4f}")
    
    print(f"\nModel saved at: {SAVE_PATH}")

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    
    main()