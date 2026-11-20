"""
AutoTech-Eval: Automated Technical Interview Screening Model Training Pipeline
Trained on HuggingFace: K-areem/AI-Interview-Questions
"""

import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import classification_report, accuracy_score
from scipy.stats import pearsonr, spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.parquet")
EVAL_PATH = os.path.join(DATA_DIR, "eval.parquet")

ROLE_RULES = {
    'Software Engineer & OOP Specialist': [
        'uml', 'class diagram', 'use case', 'object-oriented', 'oop', 'java', 'inheritance',
        'interface', 'polymorphism', 'python', 'c++', 'design pattern', 'builder', 'adapter',
        'singleton', 'factory', 'encapsulation', 'abstraction', 'state pattern', 'package'
    ],
    'System Architect & Backend Engineer': [
        'architecture', '4+1', 'system', 'subsystem', 'component', 'microservices', 'service',
        'database', 'sql', 'transaction', 'acid', 'concurrency', 'multithreading', 'scale',
        'distributed', 'rest', 'api', 'state machine', 'sequence diagram', 'domain model'
    ],
    'AI & Machine Learning Engineer': [
        'machine learning', 'ai', 'model', 'dataset', 'algorithm', 'neural', 'deep learning',
        'training', 'feature', 'prediction', 'classification', 'regression', 'nlp', 'vision',
        'data mining', 'information retrieval', 'evaluation', 'loss', 'optimization'
    ],
    'DevOps, QA & Software Process Engineer': [
        'testing', 'unit test', 'integration test', 'agile', 'scrum', 'waterfall', 'unified process',
        'srs', 'requirements', 'refactoring', 'maintenance', 'change management', 'documentation',
        'sphinx', 'version control', 'git', 'security', 'hash', 'cryptography', 'deployment'
    ],
    'Big Data & Cloud Data Engineer': [
        'hbase', 'hadoop', 'spark', 'hdfs', 'mapreduce', 'hive', 'kafka', 'big data',
        'pipeline', 'nosql', 'cluster', 'data warehouse', 'storage', 'partition'
    ]
}

def extract_qa(text):
    pattern = re.compile(r'<s>\[INST\]\s*(.*?)\s*\[/INST\]\s*(.*?)(?:</s>|$)', re.DOTALL)
    m = pattern.search(text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, None

def assign_role(question, answer):
    combined = (question + " " + answer).lower()
    for role, keywords in ROLE_RULES.items():
        if any(kw in combined for kw in keywords):
            return role
    return 'Full-Stack & System Fundamentals'

def load_and_preprocess():
    print(f"Loading data from {DATA_DIR}...")
    df_train = pd.read_parquet(TRAIN_PATH)
    df_eval = pd.read_parquet(EVAL_PATH)

    train_data = []
    for text in df_train['text']:
        q, a = extract_qa(text)
        if q and a:
            role = assign_role(q, a)
            train_data.append({'question': q, 'answer': a, 'role': role})

    eval_data = []
    for text in df_eval['text']:
        q, a = extract_qa(text)
        if q and a:
            role = assign_role(q, a)
            eval_data.append({'question': q, 'answer': a, 'role': role})

    df_train_clean = pd.DataFrame(train_data)
    df_eval_clean = pd.DataFrame(eval_data)
    print(f"Loaded {len(df_train_clean)} train rows, {len(df_eval_clean)} eval rows.")
    return df_train_clean, df_eval_clean

def train_pipeline(df_train, df_eval):
    print("Training Role Classification Model...")
    # Train text classifier to map questions to target job roles
    role_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words='english')
    X_train_role = role_vectorizer.fit_transform(df_train['question'])
    y_train_role = df_train['role']

    role_classifier = LogisticRegression(max_iter=1000, C=1.0)
    role_classifier.fit(X_train_role, y_train_role)

    X_eval_role = role_vectorizer.transform(df_eval['question'])
    y_eval_role = df_eval['role']
    eval_preds = role_classifier.predict(X_eval_role)
    acc = accuracy_score(y_eval_role, eval_preds)
    print(f"Role Classifier Eval Accuracy: {acc * 100:.2f}%")

    print("\nTraining Semantic Rubric & Evaluation Engine...")
    # Train LSA / Semantic Space on all corpus answers and questions
    all_corpus_text = list(df_train['question']) + list(df_train['answer'])
    semantic_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, stop_words='english')
    semantic_tfidf = semantic_vectorizer.fit_transform(all_corpus_text)

    # 128-dimensional dense semantic embedding via SVD
    svd = TruncatedSVD(n_components=128, random_state=42)
    svd.fit(semantic_tfidf)

    # Precompute Question Embeddings and Role Catalog for instantaneous retrieval
    print("Building Role Catalog for interactive interview sessions...")
    roles = list(df_train['role'].unique())
    catalog = {}
    for r in roles:
        role_subset = df_train[df_train['role'] == r].copy()
        # Add eval subset for variety
        eval_subset = df_eval[df_eval['role'] == r].copy()
        combined_subset = pd.concat([role_subset, eval_subset], ignore_index=True)
        catalog[r] = combined_subset[['question', 'answer']].to_dict('records')
        print(f" - {r}: {len(catalog[r])} available interview questions")

    # Evaluate scoring calibration on eval set (simulate candidate variations)
    print("\nEvaluating scoring reliability on evaluation set...")
    eval_sim_scores = []
    eval_gt_lengths = []
    for idx, row in df_eval.iloc[:300].iterrows():
        ref = row['answer']
        # Candidate answer variation: 80% tokens retained + minor noise
        tokens = ref.split()
        if len(tokens) > 5:
            cand = " ".join(tokens[:int(len(tokens) * 0.85)])
        else:
            cand = ref

        # Compute semantic cosine similarity
        ref_vec = svd.transform(semantic_vectorizer.transform([ref]))[0]
        cand_vec = svd.transform(semantic_vectorizer.transform([cand]))[0]
        cos_sim = np.dot(ref_vec, cand_vec) / (np.linalg.norm(ref_vec) * np.linalg.norm(cand_vec) + 1e-9)
        eval_sim_scores.append(cos_sim)
        eval_gt_lengths.append(len(tokens))

    print(f"Mean Semantic Sim on perturbed answers: {np.mean(eval_sim_scores):.4f}")

    artifacts = {
        'role_vectorizer': role_vectorizer,
        'role_classifier': role_classifier,
        'semantic_vectorizer': semantic_vectorizer,
        'svd': svd,
        'roles': roles,
        'metrics': {
            'role_classifier_accuracy': float(acc),
            'train_size': len(df_train),
            'eval_size': len(df_eval),
            'total_size': len(df_train) + len(df_eval)
        }
    }

    model_path = os.path.join(BASE_DIR, "model_artifacts.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"Saved model artifacts to {model_path}")

    catalog_path = os.path.join(BASE_DIR, "dataset_catalog.json")
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
    print(f"Saved question catalog to {catalog_path}")

    return artifacts, catalog

if __name__ == "__main__":
    df_train, df_eval = load_and_preprocess()
    train_pipeline(df_train, df_eval)
