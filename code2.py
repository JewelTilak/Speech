# ==============================
# HUMANOID SCHOOL SPEECH-TO-SPEECH BOT
# ==============================

import re
import nltk
import numpy as np
from numpy.linalg import norm
from nltk.tokenize import word_tokenize, sent_tokenize
from gensim.models import Word2Vec
import speech_recognition as sr
import pyttsx3
import os

# -------------------------------
# STEP 0: Download NLTK tokenizer (first run only)
# -------------------------------
nltk.download('punkt')

# -------------------------------
# STEP 1: SCHOOL DATA
# -------------------------------
text = """
Juhu Parle Education’s Society’s Utpal Shanghvi Global School and Prabhavati Padamshi Soni International Junior College is one of the topmost international schools in Mumbai following the Cambridge International curriculum right from Preschool up to A Level.

Along with a stellar academic record, we are renowned for our range of co-curricular activities that offer our students the ideal platform for expressing themselves and attaining their highest potential. We instil in our students the desire to develop an informed curiosity, to question and explore, and apply their cognitive processes to everything they experience. This is implemented through several unique methods of learning that makes every student look forward to a new day at school.

We hope to create a community of thinkers that will drive a new wave of thought and propel the world into an avant-garde kind of leadership that embraces the current trends and creates new ones; whilst still holding onto their precious cultural roots. Our keen focus on our students, commitment to excellence and dedication to consistent improvement with the changing times empowers our students to succeed in every arena of life. Our greatest strength lies in our commitment to creating a better world for our students- the shaping of an ideal world bit by bit.

It is this core philosophy that has paid off and we have emerged as one of the finest educational institutions in Mumbai and it is with great pleasure and humility that we call ourselves- ‘Not just another school’.

Fuelled by our philosophy, we have a powerful and dynamic team that constantly incorporates the latest and best educational practices; thus making USGS and PPSIJC one of the most sought-after and unparalleled schools in Mumbai.
"""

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
    print("Skip-Gram model trained and saved.")

# Knowledge base: each sentence is a "knowledge unit"
knowledge_base = sentences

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
# STEP 5: SET UP SPEECH RECOGNITION & TTS
# -------------------------------
recognizer = sr.Recognizer()
mic = sr.Microphone()

engine = pyttsx3.init()
engine.setProperty('rate', 150)  # speed
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# -------------------------------
# STEP 6: RUN SPEECH-TO-SPEECH BOT
# -------------------------------
print("Humanoid NLP Speech Bot Ready. Speak 'exit' to quit.\n")

while True:
    with mic as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        query = recognizer.recognize_google(audio)
        print("You said:", query)
        if query.lower() in ["exit", "quit", "bye"]:
            speak("Goodbye!")
            break

        answer = get_best_answer(query, model, knowledge_base)
        print("Bot:", answer)
        speak(answer)

    except sr.UnknownValueError:
        print("Sorry, I could not understand that.")
        speak("Sorry, I could not understand that.")
    except sr.RequestError:
        print("Could not request results; check your internet connection.")
        speak("Could not request results; check your internet connection.")
