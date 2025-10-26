import re
import nltk
import numpy as np
from numpy.linalg import norm
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
import os

nltk.download('punkt')

answers_file = "school_ans.txt"

if not os.path.exists(answers_file):
    print(f"{answers_file} not found. Please create it.")
    exit()

with open(answers_file, "r", encoding="utf-8") as f:
    answers = [line.strip() for line in f if line.strip()]

if not answers:
    print(f"{answers_file} is empty. Add answers.")
    exit()

tokenized_answers = [
    word_tokenize(re.sub(r'[^a-zA-Z\s]', '', a.lower()))
    for a in answers
]

tokenized_answers = [tokens for tokens in tokenized_answers if tokens]

model_file = "answers_skipgram.model"

if os.path.exists(model_file):
    model = Word2Vec.load(model_file)
else:
    model = Word2Vec(vector_size=100, window=5, min_count=1, sg=1)
    model.build_vocab(tokenized_answers)
    model.train(tokenized_answers, total_examples=model.corpus_count, epochs=50)
    model.save(model_file)

def preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return word_tokenize(text)

def sentence_vector(sentence, model):
    words = preprocess(sentence)
    vectors = [model.wv[w] for w in words if w in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

def cosine_similarity(a, b):
    if norm(a) == 0 or norm(b) == 0:
        return 0
    return np.dot(a, b) / (norm(a) * norm(b))

# Keyword mapping fallback
keyword_map = {
    "principal": "The principal is Mrs. Sharma.",
    "timing": "The school timings are 8:00 AM to 3:00 PM.",
    "teachers": "The school has 25 teachers.",
    "grades": "We offer grades 1 to 10.",
    "library": "The school library has over 5000 books.",
    "science lab": "Science lab is fully equipped.",
    "computer lab": "Computer lab has 40 PCs.",
    "music": "Music classes are available.",
    "art": "Art classes are available.",
    "sports": "Sports include football, cricket, and basketball.",
    "bus": "School buses cover 10 routes.",
    "cafeteria": "The cafeteria serves healthy meals.",
    "admission": "Admissions open in March every year.",
    "uniform": "School uniform is mandatory.",
    "playground": "The school has a playground.",
    "auditorium": "The school has an auditorium and it is on the 4th Floor.",
    "wifi": "The school has Wi-Fri in the library."
}


def get_best_answer(query, model, answers):
    for key in keyword_map:
        if key in query.lower():
            return keyword_map[key]

    query_vec = sentence_vector(query, model)
    best_score = -1
    best_answer = "I’m not sure about that."
    for answer in answers:
        ans_vec = sentence_vector(answer, model)
        sim = cosine_similarity(query_vec, ans_vec)
        if sim > best_score:
            best_score = sim
            best_answer = answer
    return best_answer

print("School Q&A Bot Ready. Type 'exit' to quit.\n")

while True:
    query = input("You: ").strip()
    if query.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break
    answer = get_best_answer(query, model, answers)
    print("Bot:", answer)
    print()
