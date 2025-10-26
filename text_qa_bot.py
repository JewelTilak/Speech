# ==============================
# TEXT-BASED Q&A BOT USING SENTENCE EMBEDDINGS
# ==============================

import os
import numpy as np
from numpy.linalg import norm
from sentence_transformers import SentenceTransformer

# -------------------------------
# STEP 1: Load knowledge base
# -------------------------------
data_file = "tinyshake.txt"  # replace with your txt file

if not os.path.exists(data_file):
    print(f"Error: '{data_file}' not found.")
    exit()

with open(data_file, "r", encoding="utf-8") as f:
    knowledge_base = [line.strip() for line in f if line.strip()]

print(f"✅ Loaded {len(knowledge_base)} lines from '{data_file}'")

# -------------------------------
# STEP 2: Load sentence-transformer model
# -------------------------------
print("Loading sentence-transformer model...")
model = SentenceTransformer('all-MiniLM-L6-v2')  # lightweight & fast
sentence_vectors = model.encode(knowledge_base)
print("✅ Model loaded and knowledge base encoded.\n")

# -------------------------------
# STEP 3: Helper function for similarity
# -------------------------------
def cosine_similarity(a, b):
    if norm(a) == 0 or norm(b) == 0:
        return 0
    return np.dot(a, b) / (norm(a) * norm(b))

def get_best_answer(query):
    query_vec = model.encode([query])[0]
    best_score = -1
    best_sentence = "I’m not sure about that."
    for sent, vec in zip(knowledge_base, sentence_vectors):
        sim = cosine_similarity(query_vec, vec)
        if sim > best_score:
            best_score = sim
            best_sentence = sent
    return best_sentence

# -------------------------------
# STEP 4: Run the bot
# -------------------------------
print("Text Q&A Bot Ready. Type 'exit' to quit.\n")

while True:
    query = input("You: ").strip()
    if query.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break
    answer = get_best_answer(query)
    print("Bot:", answer)
    print()
