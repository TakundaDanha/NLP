import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import string
from collections import Counter
import re
import zipfile
import contractions
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

zip_path = "Lab1/harry_potter"
extracted_path = "harry_potter/HP1.txt"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extract("harry_potter/HP1.txt", path=".")

with open(extracted_path, 'r', encoding='utf-8') as file:
    text = file.read()

paragraphs = text.split('\n')
paragraph = ' '.join(paragraphs[0:11])

expanded_text = contractions.fix(paragraph)
cleaned_text = re.sub(f'[{string.punctuation}]', ' ', expanded_text.lower())
words = [word for word in cleaned_text.split() if word]

unique_words = []
seen = set()
for word in words:
    if word not in seen:
        unique_words.append(word)
        seen.add(word)

word_to_index = {word: idx for idx, word in enumerate(unique_words)}
index_to_word = {idx: word for word, idx in word_to_index.items()}

window_size = 2
skip_gram_pairs = []

for i, focal_word in enumerate(words):
    for j in range(max(0, i - window_size), min(len(words), i + window_size + 1)):
        if i != j:
            skip_gram_pairs.append((word_to_index[focal_word], word_to_index[words[j]]))

skip_gram_pairs = np.array(skip_gram_pairs)

def introduce_label_errors(pairs, error_percentage):
    corrupted_pairs = pairs.copy()
    num_errors = int(len(pairs) * error_percentage)
    error_indices = np.random.choice(len(pairs), num_errors, replace=False)
    
    for idx in error_indices:
        corrupted_pairs[idx, 1] = np.random.randint(0, vocab_size)
    
    return corrupted_pairs

vocab_size = len(unique_words)
embedding_dim = 100
learning_rate = 0.5
epochs = 10000
error_percentages = [0.0, 0.1, 0.2, 0.3, 0.5]

models = {}
results = {}

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SkipGramModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.linear = nn.Linear(embedding_dim, vocab_size)
        nn.init.normal_(self.embedding.weight, mean=0, std=0.01)
        nn.init.normal_(self.linear.weight, mean=0, std=0.01)

    def forward(self, input_indices):
        embeds = self.embedding(input_indices)
        output = self.linear(embeds)
        return output

for error_pct in error_percentages:
    print(f"\nTraining model with {error_pct*100}% label errors")
    
    corrupted_pairs = introduce_label_errors(skip_gram_pairs, error_pct)
    
    model = SkipGramModel(vocab_size, embedding_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    input_indices = torch.tensor(corrupted_pairs[:, 0], dtype=torch.long)
    target_indices = torch.tensor(corrupted_pairs[:, 1], dtype=torch.long)
    
    losses = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(input_indices)
        loss = criterion(output, target_indices)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")
    
    models[error_pct] = model
    results[error_pct] = {
        'losses': losses,
        'final_loss': losses[-1],
        'embeddings': model.embedding.weight.detach().numpy()
    }

model = models[0.0]

def inference_function(one_hot_vector, model, vocab_size, embedding_dim):
    if len(one_hot_vector) != vocab_size:
        raise ValueError(f"One-hot vector must have length {vocab_size}")
    
    word_index = np.argmax(one_hot_vector)
    index_tensor = torch.tensor([word_index], dtype=torch.long)
    embedding = model.embedding(index_tensor).detach().numpy()
    return embedding[0]

def get_embedding(word, word_to_index, model):
    index = word_to_index.get(word, -1)
    if index == -1:
        return None
    index_tensor = torch.tensor([index], dtype=torch.long)
    embedding = model.embedding(index_tensor).detach().numpy()
    return embedding[0]

def create_one_hot(word, word_to_index, vocab_size):
    one_hot = np.zeros(vocab_size)
    index = word_to_index.get(word, -1)
    if index != -1:
        one_hot[index] = 1
    return one_hot

def find_similar_words(target_word, word_to_index, model, top_k=5):
    target_embedding = get_embedding(target_word, word_to_index, model)
    if target_embedding is None:
        return []
    
    similarities = []
    for word, idx in word_to_index.items():
        if word != target_word:
            word_embedding = get_embedding(word, word_to_index, model)
            similarity = np.dot(target_embedding, word_embedding) / (np.linalg.norm(target_embedding) * np.linalg.norm(word_embedding))
            similarities.append((word, similarity))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]

def calculate_embedding_similarity(emb1, emb2):
    similarities = []
    for i in range(len(emb1)):
        sim = np.dot(emb1[i], emb2[i]) / (np.linalg.norm(emb1[i]) * np.linalg.norm(emb2[i]))
        similarities.append(sim)
    return np.mean(similarities)

def analyze_embedding_quality(model, word_list, word_to_index):
    quality_scores = []
    for word in word_list:
        if word in word_to_index:
            similar_words = find_similar_words(word, word_to_index, model, top_k=3)
            if similar_words:
                avg_similarity = np.mean([sim for _, sim in similar_words])
                quality_scores.append(avg_similarity)
    return np.mean(quality_scores) if quality_scores else 0

print("\nAnalyzing effects of label errors:")
print("Error % | Final Loss | Avg Similarity | Quality Score")
print("-" * 55)

test_words = ['harry', 'the', 'and', 'was', 'to'] if all(w in word_to_index for w in ['harry', 'the', 'and', 'was', 'to']) else list(word_to_index.keys())[:5]

clean_embeddings = results[0.0]['embeddings']
for error_pct in error_percentages:
    final_loss = results[error_pct]['final_loss']
    embeddings = results[error_pct]['embeddings']
    similarity_to_clean = calculate_embedding_similarity(clean_embeddings, embeddings)
    quality_score = analyze_embedding_quality(models[error_pct], test_words, word_to_index)
    
    print(f"{error_pct:6.1f} | {final_loss:10.4f} | {similarity_to_clean:14.4f} | {quality_score:12.4f}")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
for error_pct in error_percentages:
    plt.plot(results[error_pct]['losses'], label=f'{error_pct*100}% errors')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss vs Label Error Rate')
plt.legend()
plt.ylim(0, 10)

plt.subplot(1, 3, 2)
similarities = [calculate_embedding_similarity(clean_embeddings, results[pct]['embeddings']) for pct in error_percentages]
plt.plot([pct*100 for pct in error_percentages], similarities, 'bo-')
plt.xlabel('Label Error Percentage (%)')
plt.ylabel('Similarity to Clean Embeddings')
plt.title('Embedding Degradation')
plt.grid(True)

plt.subplot(1, 3, 3)
quality_scores = [analyze_embedding_quality(models[pct], test_words, word_to_index) for pct in error_percentages]
plt.plot([pct*100 for pct in error_percentages], quality_scores, 'ro-')
plt.xlabel('Label Error Percentage (%)')
plt.ylabel('Embedding Quality Score')
plt.title('Embedding Quality vs Error Rate')
plt.grid(True)

plt.tight_layout()
plt.savefig("Lab1/label_error_analysis.png")
plt.show()

embeddings = results[0.0]['embeddings']
tsne = TSNE(n_components=2, random_state=42)
embeddings_2d = tsne.fit_transform(embeddings)

plt.figure(figsize=(10, 8))
for i, word in enumerate(unique_words):
    plt.scatter(embeddings_2d[i, 0], embeddings_2d[i, 1], marker='o')
    plt.text(embeddings_2d[i, 0] + 0.1, embeddings_2d[i, 1] + 0.1, word, fontsize=9)
plt.title("t-SNE Visualization of Word Embeddings")
plt.savefig("Lab1/embeddings_tsne.png")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(range(0, epochs), results[0.0]['losses'], label='Training Loss (0% errors)')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.ylim(0, 10)  
plt.legend()
plt.savefig("Lab1/loss_curve.png")
plt.show()

word = "drive"
embedding = get_embedding(word, word_to_index, model)
print(f"Embedding for '{word}':", embedding[:5] if embedding is not None else "Word not found")

one_hot_example = create_one_hot(word, word_to_index, vocab_size)
if np.sum(one_hot_example) > 0:
    embedding_from_onehot = inference_function(one_hot_example, model, vocab_size, embedding_dim)
    print(f"Embedding from one-hot for '{word}':", embedding_from_onehot[:5])

if "harry" in word_to_index:
    similar_words = find_similar_words("harry", word_to_index, model)
    print(f"Words similar to 'harry': {similar_words}")