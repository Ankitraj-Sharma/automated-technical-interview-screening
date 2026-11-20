import json

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AutoTech-Eval: Automated Technical Interview Screening\n",
                "### Domain-Specific AI Model Training, Semantic Rubric Scoring, and Role-Based Candidate Evaluation\n",
                "**Dataset**: [K-areem/AI-Interview-Questions](https://huggingface.co/datasets/K-areem/AI-Interview-Questions)\n",
                "---\n",
                "This notebook presents the end-to-end Machine Learning pipeline for training an automated technical interview screening system:\n",
                "1. Dataset Ingestion (Train: 4,653 and Eval: 1,164 samples in Parquet format)\n",
                "2. Data Cleaning & Instruction Parsing (`<s>[INST]...[/INST]...</s>`)\n",
                "3. Job Role Taxonomy Clustering & Classifier Training\n",
                "4. Dense Semantic Representation (LSA / SVD on N-Gram TF-IDF)\n",
                "5. Multi-Tier Semantic Rubric Scoring Formulation\n",
                "6. Statistical Evaluation & Correlation Benchmarking\n",
                "7. Interactive In-Notebook Mock Interview Demo"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Environment Setup & Dependency Verification\n",
                "import os\n",
                "import re\n",
                "import json\n",
                "import pickle\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "from sklearn.feature_extraction.text import TfidfVectorizer\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.decomposition import TruncatedSVD\n",
                "from sklearn.metrics import accuracy_score, classification_report\n",
                "\n",
                "print('Core libraries successfully imported!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Loading Parquet Datasets\n",
                "data_dir = 'data'\n",
                "train_path = os.path.join(data_dir, 'train.parquet')\n",
                "eval_path = os.path.join(data_dir, 'eval.parquet')\n",
                "\n",
                "# Load parquet files\n",
                "df_train_raw = pd.read_parquet(train_path)\n",
                "df_eval_raw = pd.read_parquet(eval_path)\n",
                "\n",
                "print(f'Raw Train samples: {len(df_train_raw)}')\n",
                "print(f'Raw Eval samples: {len(df_eval_raw)}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Instruction Parsing and Extraction\n",
                "pattern = re.compile(r'<s>\\[INST\\]\\s*(.*?)\\s*\\[/INST\\]\\s*(.*?)(?:</s>|$)', re.DOTALL)\n",
                "\n",
                "def parse_qa(df):\n",
                "    data = []\n",
                "    for t in df['text']:\n",
                "        m = pattern.search(t)\n",
                "        if m:\n",
                "            data.append({'question': m.group(1).strip(), 'answer': m.group(2).strip()})\n",
                "    return pd.DataFrame(data)\n",
                "\n",
                "df_train = parse_qa(df_train_raw)\n",
                "df_eval = parse_qa(df_eval_raw)\n",
                "\n",
                "print(f'Parsed Train instances: {len(df_train)}')\n",
                "print(f'Parsed Eval instances: {len(df_eval)}')\n",
                "print('Sample Question:', df_train.iloc[0]['question'])\n",
                "print('Sample Answer:', df_train.iloc[0]['answer'])"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Job Role Categorization & Ontology Mapping\n",
                "ROLE_RULES = {\n",
                "    'Software Engineer & OOP Specialist': [\n",
                "        'uml', 'class diagram', 'use case', 'object-oriented', 'oop', 'java', 'inheritance',\n",
                "        'interface', 'polymorphism', 'python', 'c++', 'design pattern', 'builder', 'adapter',\n",
                "        'singleton', 'factory', 'encapsulation', 'abstraction', 'state pattern', 'package'\n",
                "    ],\n",
                "    'System Architect & Backend Engineer': [\n",
                "        'architecture', '4+1', 'system', 'subsystem', 'component', 'microservices', 'service',\n",
                "        'database', 'sql', 'transaction', 'acid', 'concurrency', 'multithreading', 'scale',\n",
                "        'distributed', 'rest', 'api', 'state machine', 'sequence diagram', 'domain model'\n",
                "    ],\n",
                "    'AI & Machine Learning Engineer': [\n",
                "        'machine learning', 'ai', 'model', 'dataset', 'algorithm', 'neural', 'deep learning',\n",
                "        'training', 'feature', 'prediction', 'classification', 'regression', 'nlp', 'vision',\n",
                "        'data mining', 'information retrieval', 'evaluation', 'loss', 'optimization'\n",
                "    ],\n",
                "    'DevOps, QA & Software Process Engineer': [\n",
                "        'testing', 'unit test', 'integration test', 'agile', 'scrum', 'waterfall', 'unified process',\n",
                "        'srs', 'requirements', 'refactoring', 'maintenance', 'change management', 'documentation',\n",
                "        'sphinx', 'version control', 'git', 'security', 'hash', 'cryptography', 'deployment'\n",
                "    ],\n",
                "    'Big Data & Cloud Data Engineer': [\n",
                "        'hbase', 'hadoop', 'spark', 'hdfs', 'mapreduce', 'hive', 'kafka', 'big data',\n",
                "        'pipeline', 'nosql', 'cluster', 'data warehouse', 'storage', 'partition'\n",
                "    ]\n",
                "}\n",
                "\n",
                "def assign_role(q, a):\n",
                "    combined = (q + ' ' + a).lower()\n",
                "    for role, keywords in ROLE_RULES.items():\n",
                "        if any(kw in combined for kw in keywords):\n",
                "            return role\n",
                "    return 'Full-Stack & System Fundamentals'\n",
                "\n",
                "df_train['role'] = [assign_role(r['question'], r['answer']) for _, r in df_train.iterrows()]\n",
                "df_eval['role'] = [assign_role(r['question'], r['answer']) for _, r in df_eval.iterrows()]\n",
                "\n",
                "print('Role Distribution in Training Set:')\n",
                "print(df_train['role'].value_counts())"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Training the Role Classification Model\n",
                "role_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words='english')\n",
                "X_train_role = role_vec.fit_transform(df_train['question'])\n",
                "y_train_role = df_train['role']\n",
                "\n",
                "role_clf = LogisticRegression(max_iter=1000, C=1.0)\n",
                "role_clf.fit(X_train_role, y_train_role)\n",
                "\n",
                "X_eval_role = role_vec.transform(df_eval['question'])\n",
                "y_eval_role = df_eval['role']\n",
                "y_pred_role = role_clf.predict(X_eval_role)\n",
                "\n",
                "acc = accuracy_score(y_eval_role, y_pred_role)\n",
                "print(f'Role Classifier Eval Accuracy: {acc * 100:.2f}%')\n",
                "print(classification_report(y_eval_role, y_pred_role))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Training the Semantic Rubric & Embedding Engine\n",
                "all_corpus_text = list(df_train['question']) + list(df_train['answer'])\n",
                "sem_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, stop_words='english')\n",
                "sem_tfidf = sem_vec.fit_transform(all_corpus_text)\n",
                "\n",
                "# 128-dimensional latent semantic representation\n",
                "svd = TruncatedSVD(n_components=128, random_state=42)\n",
                "svd.fit(sem_tfidf)\n",
                "\n",
                "print(f'Trained SVD Semantic Space: {svd.components_.shape}')\n",
                "print(f'Explained Variance Ratio Sum: {svd.explained_variance_ratio_.sum() * 100:.2f}%')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 7. Candidate Scoring & Feedback Function\n",
                "STOP_WORDS = set(['the', 'a', 'an', 'is', 'in', 'to', 'and', 'of', 'for', 'by', 'that', 'it', 'on', 'with', 'as', 'are', 'was', 'were'])\n",
                "\n",
                "def evaluate_candidate_answer(question, candidate_answer, reference_answer):\n",
                "    # A. Semantic Cosine Similarity\n",
                "    ref_embed = svd.transform(sem_vec.transform([reference_answer]))[0]\n",
                "    cand_embed = svd.transform(sem_vec.transform([candidate_answer]))[0]\n",
                "    cos_sim = np.dot(ref_embed, cand_embed) / (np.linalg.norm(ref_embed) * np.linalg.norm(cand_embed) + 1e-9)\n",
                "    cos_sim = max(0.0, min(1.0, float(cos_sim)))\n",
                "\n",
                "    # B. Keyword Recall\n",
                "    ref_words = set(re.findall(r'\\b[a-zA-Z0-9_\\-\\+]{3,}\\b', reference_answer.lower())) - STOP_WORDS\n",
                "    cand_words = set(re.findall(r'\\b[a-zA-Z0-9_\\-\\+]{3,}\\b', candidate_answer.lower())) - STOP_WORDS\n",
                "    hits = ref_words & cand_words\n",
                "    misses = ref_words - cand_words\n",
                "    kw_recall = len(hits) / max(len(ref_words), 1)\n",
                "\n",
                "    # C. Depth Score\n",
                "    depth = min(1.0, len(candidate_answer.split()) / max(len(reference_answer.split()) * 0.75, 10))\n",
                "\n",
                "    # D. Composite Grade (0 - 100)\n",
                "    final_grade = (0.50 * cos_sim + 0.30 * kw_recall + 0.20 * depth) * 100.0\n",
                "    \n",
                "    return {\n",
                "        'score': round(final_grade, 1),\n",
                "        'semantic_similarity': round(cos_sim * 100, 1),\n",
                "        'keyword_recall': round(kw_recall * 100, 1),\n",
                "        'depth': round(depth * 100, 1),\n",
                "        'hit_keywords': list(hits)[:6],\n",
                "        'missed_keywords': list(misses)[:6]\n",
                "    }\n",
                "\n",
                "# Test on sample question\n",
                "sample_q = df_eval.iloc[0]['question']\n",
                "sample_ref = df_eval.iloc[0]['answer']\n",
                "sample_cand = 'UML facilitates software system analysis and design using diagrams that capture static and dynamic structures.'\n",
                "\n",
                "print('Question:', sample_q)\n",
                "res = evaluate_candidate_answer(sample_q, sample_cand, sample_ref)\n",
                "print('Evaluation Result:', json.dumps(res, indent=2))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 8. Interactive Job-Role Mock Interviewer Demo\n",
                "def run_mock_interview(target_role='System Architect & Backend Engineer', num_q=3):\n",
                "    role_questions = df_eval[df_eval['role'] == target_role].sample(n=num_q, random_state=42)\n",
                "    print(f'=== Starting Technical Mock Interview for: {target_role} ===\\n')\n",
                "    scores = []\n",
                "    for idx, (_, row) in enumerate(role_questions.iterrows(), 1):\n",
                "        print(f'[Question {idx} of {num_q}]')\n",
                "        print(row['question'])\n",
                "        # Simulated candidate input\n",
                "        simulated_answer = row['answer'][:int(len(row['answer']) * 0.85)]\n",
                "        print(f'Candidate Answer: {simulated_answer}')\n",
                "        eval_out = evaluate_candidate_answer(row['question'], simulated_answer, row['answer'])\n",
                "        scores.append(eval_out['score'])\n",
                "        print(f'-> Score: {eval_out[\"score\"]}/100 | Hits: {eval_out[\"hit_keywords\"]}\\n')\n",
                "    print(f'=== Final Interview Grade: {np.mean(scores):.1f}/100 ===')\n",
                "\n",
                "run_mock_interview('System Architect & Backend Engineer', 3)"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = r"C:\Users\ankit\.gemini\antigravity\scratch\automated_technical_interview_screening\automated_technical_interview_screening.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)
print("Notebook written successfully.")
