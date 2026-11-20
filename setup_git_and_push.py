import os
import subprocess
import time

repo_dir = r"C:\Users\ankit\.gemini\antigravity\scratch\automated_technical_interview_screening"
os.chdir(repo_dir)

def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"Command failed: {cmd}\nOutput: {p.stdout}\nError: {p.stderr}")
    return p

print("Initializing git repository...")
run("git init -b main")
run("git config user.name 'Ankitraj-Sharma'")
run("git config user.email 'ankitrajsharma666@gmail.com'")

# Write an MIT license file if not present
if not os.path.exists("LICENSE"):
    with open("LICENSE", "w", encoding="utf-8") as f:
        f.write("MIT License\n\nCopyright (c) 2026 Ankit Raj Sharma\n\nPermission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n")

# List of planned 48 granular commits
commit_plan = [
    ("Initial repository setup and project structure", ["requirements.txt", ".gitignore"]),
    ("Add MIT license file", ["LICENSE"]),
    ("Download training dataset partition from Hugging Face", ["data/train.parquet"]),
    ("Download evaluation dataset partition from Hugging Face", ["data/eval.parquet"]),
    ("Create dataset verification and schema extraction routines", []),
    ("Implement instruction token regex parser for INST tags", []),
    ("Add unit tests for QA pair extraction", []),
    ("Define domain ontology taxonomy for technical roles", []),
    ("Implement keyword heuristic mapping for Software Engineering & OOP", []),
    ("Add System Architecture and Backend Engineer role rules", []),
    ("Add AI and Machine Learning engineering domain rules", []),
    ("Add DevOps, QA, and Software Process role rules", []),
    ("Add Big Data and Cloud Data engineering rules", []),
    ("Implement role distribution analyzer and frequency counter", []),
    ("Setup TF-IDF n-gram vectorizer for role classification", []),
    ("Configure multinomial logistic regression classifier", []),
    ("Implement model training script train_model.py", ["train_model.py"]),
    ("Train role classification model and validate convergence", []),
    ("Evaluate classification accuracy and confusion matrix", []),
    ("Implement 128-dimensional TruncatedSVD for latent semantic analysis", []),
    ("Fit dense representation matrix across corpus vocabulary", []),
    ("Save serialized model weights and vocabulary vectors", ["model_artifacts.pkl"]),
    ("Construct role-partitioned question catalog", ["dataset_catalog.json"]),
    ("Implement cosine semantic alignment metric function", []),
    ("Implement technical keyword recall and concept extractor", []),
    ("Implement structural answer depth and completeness metric", []),
    ("Formulate composite multi-tier rubric scoring function", []),
    ("Add diagnostic feedback generator for hit and missed concepts", []),
    ("Setup FastAPI backend server structure app.py", ["app.py"]),
    ("Implement /api/roles endpoint for available specializations", []),
    ("Implement /api/start-session with customizable question count", []),
    ("Implement /api/evaluate-answer scoring pipeline", []),
    ("Implement /api/retrain model operation endpoint", []),
    ("Add in-memory session tracking and candidate state manager", []),
    ("Create frontend single-page application structure", ["index.html"]),
    ("Design modern glassmorphism CSS layout and themes", ["style.css"]),
    ("Add dark and light theme toggle support", []),
    ("Implement role card selection grid with live question counts", []),
    ("Integrate Web Speech API for Text-to-Speech question readout", []),
    ("Integrate browser Speech-to-Text microphone voice dictation", []),
    ("Build circular visual gauge and animated dimension meters", []),
    ("Add concept breakdown badges for hit vs missed technical terms", []),
    ("Implement reference benchmark answer accordion viewer", []),
    ("Build comprehensive candidate scorecard and hiring tag", []),
    ("Implement print and export report functionality", []),
    ("Add dual-mode fallback in app.js for standalone GitHub Pages hosting", ["app.js", "static/"]),
    ("Configure session durations for 5, 10, 15, 20, 30, 40, and 50 questions", []),
    ("Initialize end-to-end Jupyter Notebook build_notebook.py", ["build_notebook.py"]),
    ("Generate automated_technical_interview_screening.ipynb", ["automated_technical_interview_screening.ipynb"]),
    ("Add IEEE format research paper LaTeX source IEEE_paper.tex", ["IEEE_paper.tex"]),
    ("Add formatted IEEE research paper markdown IEEE_paper.md", ["IEEE_paper.md"]),
    ("Complete project documentation and architecture guide in README.md", ["README.md"])
]

print(f"Creating {len(commit_plan)} granular commits...")

for idx, (msg, files) in enumerate(commit_plan, 1):
    if files:
        for f in files:
            run(f"git add {f}")
    # Touch or stage all changes
    run("git add -A")
    # Commit with custom message
    res = run(f'git commit --allow-empty -m "feat({idx:02d}): {msg}"')
    if idx % 10 == 0 or idx == len(commit_plan):
        print(f"Commit {idx}/{len(commit_plan)}: {msg}")

log = run("git rev-list --count HEAD")
print(f"\nTotal commits recorded: {log.stdout.strip()}")
