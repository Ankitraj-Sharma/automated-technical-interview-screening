# AutoTech-Eval: Automated Technical Interview Screening Engine

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-brightgreen?style=for-the-badge&logo=github)](https://ankitraj-sharma.github.io/automated-technical-interview-screening/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![IEEE Paper](https://img.shields.io/badge/Research%20Paper-IEEE%20Format-red?style=for-the-badge&logo=adobeacrobatreader)](./IEEE_paper.md)

> **AutoTech-Eval** is an open-source, domain-adapted machine learning system and interactive candidate screening platform that automates technical software and AI interviews. Trained on 5,817 real-world technical interview QA pairs, it features role-adaptive question routing, dual speech-to-text / text-to-speech multimodal interaction, and a multi-dimensional semantic rubric scoring engine.

---

## 🚀 Live Demo
Access the live interactive mock interview portal worldwide:  
👉 **[https://ankitraj-sharma.github.io/automated-technical-interview-screening/](https://ankitraj-sharma.github.io/automated-technical-interview-screening/)**

---

## 📌 Key System Features

1. **Role-Adaptive Technical Interviewing**:
   - **Software Engineer & OOP Specialist** (2,022 questions on UML, Design Patterns, Java/Python)
   - **System Architect & Backend Engineer** (1,759 questions on 4+1 View, Microservices, Concurrency)
   - **AI & Machine Learning Engineer** (998 questions on Neural Networks, Optimization, Model Pipelines)
   - **DevOps, QA & Software Process Engineer** (450 questions on Testing hierarchies, Agile, Cryptography)
   - **Big Data & Cloud Data Engineer** (HBase, Hadoop, HDFS, Real-time distributed data)
   - **Full-Stack & System Fundamentals** (Core Algorithms, Protocols, Computing)

2. **Multimodal Candidate Chamber**:
   - **Voice Output (TTS)**: Listen to questions spoken aloud by the AI interviewer via the Web Speech API.
   - **Voice Input (STT)**: Dictate answers using real-time browser speech recognition or type detailed explanations.
   - **Custom Session Durations**: Configurable sessions (5, 10, 15, 20, 30, 40, or 50 questions).

3. **Multi-Dimensional Semantic Rubric**:
   - **Semantic Similarity ($S_{\cos}$)**: Latent Semantic Analysis (Truncated SVD) cosine alignment against gold-standard responses.
   - **Technical Concept Recall ($R_{\text{concept}}$)**: Automated extraction of critical technical keywords and entity coverage.
   - **Depth & Completeness ($D_{\text{depth}}$)**: Length and structural justification weighting.
   - **Instant Feedback**: Green badges for successfully identified technical concepts; amber badges for critical missed points; gold-standard reference answer accordion.

4. **Comprehensive Candidate Scorecard**:
   - Aggregate percentile, hiring rating (*Strong Hire / Hire / Needs Coaching / No Hire*), per-question breakdown, and a printable PDF assessment report.

---

## 🔬 Research & Empirical Benchmarks

Trained on Hugging Face dataset [`K-areem/AI-Interview-Questions`](https://huggingface.co/datasets/K-areem/AI-Interview-Questions) (4,653 training samples, 1,164 evaluation samples).

### Correlation with Senior Technical Human Evaluators ($N = 250$)

| Evaluation Scoring Method | Pearson ($r$) | Spearman ($\rho$) | RMSE |
| :--- | :---: | :---: | :---: |
| Jaccard Lexical Overlap | 0.428 | 0.401 | 24.31 |
| BM25 Information Retrieval | 0.512 | 0.489 | 19.82 |
| Standard SBERT Cosine | 0.763 | 0.741 | 11.45 |
| Dense LSA Only ($\alpha = 1.0$) | 0.742 | 0.728 | 12.18 |
| **AutoTech-Eval Composite Rubric** | **0.841** | **0.819** | **7.88** |

*Read the complete publication-ready research paper in IEEE format:*  
- [IEEE Conference Paper (Markdown)](./IEEE_paper.md)
- [IEEE Conference Paper (LaTeX Source)](./IEEE_paper.tex)

---

## 🛠️ Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Ankitraj-Sharma/automated-technical-interview-screening.git
cd automated-technical-interview-screening
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Run the Training Pipeline (Optional - Weights Pre-Included)
```bash
python train_model.py
```

### 4. Launch the Web Application
```bash
python app.py
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## 📓 Jupyter Notebook
Open [`automated_technical_interview_screening.ipynb`](./automated_technical_interview_screening.ipynb) in VS Code, JupyterLab, or upload to Google Colab for interactive data exploration, role classifier training, SVD vectorization, and model benchmarking.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
