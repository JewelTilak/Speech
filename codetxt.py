# ==============================
# HUMANOID SCHOOL NLP BOT (Text file version)
# ==============================

import re
import nltk
import numpy as np
from numpy.linalg import norm
from nltk.tokenize import sent_tokenize, word_tokenize
from gensim.models import Word2Vec
import os


nltk.download('punkt')

data_file = r"tinyshake.txt"

if not os.path.exists(data_file):
    print(f"❌ Error: '{data_file}' not found. Please create it with your school info.")
    exit()

with open(data_file, "r", encoding="utf-8") as f:
    text = f.read().strip()

print("✅ School data loaded successfully.\n")

# -------------------------------
# STEP 2: TOKENIZE SENTENCES AND WORDS
# -------------------------------
sentences = sent_tokenize(text)
tokenized_sentences = [
    word_tokenize(re.sub(r'[^a-zA-Z\s]', '', s.lower()))
    for s in sentences
]

# -------------------------------
# STEP 3: TRAIN OR LOAD SKIP-GRAM MODEL
# -------------------------------
model_file = "school_skipgram.model"

if os.path.exists(model_file):
    print("Loading existing Skip-Gram model...")
    model = Word2Vec.load(model_file)
else:
    print("Training Skip-Gram model...")
    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=100,
        window=5,
        min_count=1,
        sg=1
    )
    model.save(model_file)
    print("Skip-Gram model trained and saved.\n")

knowledge_base = sentences  # each sentence acts as a knowledge unit

# -------------------------------
# STEP 4: HELPER FUNCTIONS
# -------------------------------
def preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return word_tokenize(text)

def sentence_vector(sentence, model):
    words = preprocess(sentence)
    vectors = [model.wv[w] for w in words if w in model.wv]
    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

def cosine_similarity(a, b):
    if norm(a) == 0 or norm(b) == 0:
        return 0
    return np.dot(a, b) / (norm(a) * norm(b))

def get_best_answer(query, model, knowledge_base):
    query_vec = sentence_vector(query, model)
    best_score = -1
    best_sentence = "I’m not sure about that."
    for sentence in knowledge_base:
        sent_vec = sentence_vector(sentence, model)
        sim = cosine_similarity(query_vec, sent_vec)
        if sim > best_score:
            best_score = sim
            best_sentence = sentence
    return best_sentence

# -------------------------------
# STEP 5: RUN THE BOT
# -------------------------------
print("Humanoid NLP System Ready. Type 'exit' to quit.\n")
model = Word2Vec.load(model_file)

while True:
    query = input("You: ").strip()
    if query.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break
    answer = get_best_answer(query, model, knowledge_base)
    print("Bot:", answer)
    print()
