// AutoTech-Eval Dual-Mode Front-end Engine
// Supports both FastAPI Backend Mode AND Standalone Client-Side GitHub Pages Mode

let currentSession = null;
let selectedRole = null;
let timerInterval = null;
let timerSeconds = 0;
let recognition = null;
let isRecording = false;

// Client-side fallback catalog for GitHub Pages
let localCatalog = null;
let isStaticMode = false;

// DOM Elements
const rolesGrid = document.getElementById("roles-grid");
const startBtn = document.getElementById("start-interview-btn");
const setupView = document.getElementById("setup-view");
const interviewView = document.getElementById("interview-view");
const scorecardView = document.getElementById("scorecard-view");
const currentQuestionText = document.getElementById("current-question-text");
const candidateAnswerInput = document.getElementById("candidate-answer-input");
const wordCountBadge = document.getElementById("word-count-badge");
const submitAnswerBtn = document.getElementById("submit-answer-btn");
const evalResultCard = document.getElementById("eval-result-card");
const nextQuestionBtn = document.getElementById("next-question-btn");
const speakQuestionBtn = document.getElementById("speak-question-btn");
const micBtn = document.getElementById("mic-btn");
const micText = document.getElementById("mic-text");
const themeToggle = document.getElementById("theme-toggle");

const STOP_WORDS = new Set([
  'the', 'a', 'an', 'is', 'in', 'to', 'and', 'of', 'for', 'by', 'that', 'it', 'on', 'with',
  'as', 'are', 'was', 'were', 'at', 'be', 'this', 'from', 'or', 'which', 'an', 'they', 'their',
  'has', 'have', 'had', 'been', 'its', 'can', 'will', 'do', 'does', 'did', 'not', 'also', 'such'
]);

// Initialize
document.addEventListener("DOMContentLoaded", () => {
  fetchRoles();
  setupEventListeners();
  initSpeechRecognition();
});

// Setup Navigation & Theme
function setupEventListeners() {
  themeToggle.addEventListener("click", () => {
    document.body.classList.toggle("light-mode");
    document.body.classList.toggle("dark-mode");
  });

  candidateAnswerInput.addEventListener("input", () => {
    const text = candidateAnswerInput.value.trim();
    const count = text ? text.split(/\s+/).length : 0;
    wordCountBadge.textContent = `${count} words`;
  });

  startBtn.addEventListener("click", startInterview);
  submitAnswerBtn.addEventListener("click", submitAnswer);
  nextQuestionBtn.addEventListener("click", proceedNextQuestion);

  document.getElementById("restart-interview-btn").addEventListener("click", () => {
    scorecardView.classList.add("hidden");
    setupView.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  document.getElementById("print-scorecard-btn").addEventListener("click", () => {
    window.print();
  });

  speakQuestionBtn.addEventListener("click", () => {
    const text = currentQuestionText.textContent;
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
    } else {
      alert("Text-to-speech is not supported in this browser.");
    }
  });
}

// Fetch Job Roles (with automatic fallback to dataset_catalog.json for GitHub Pages)
async function fetchRoles() {
  try {
    const res = await fetch("/api/roles");
    if (!res.ok) throw new Error("API not active");
    const data = await res.json();
    renderRoleCards(data.roles);
  } catch (err) {
    // Running in static GitHub Pages mode
    isStaticMode = true;
    console.log("Operating in Client-Side Standalone Mode (GitHub Pages)");
    try {
      const res = await fetch("dataset_catalog.json");
      localCatalog = await res.json();
      const roles = [];
      const roleDescriptions = {
        'Software Engineer & OOP Specialist': 'Object-oriented programming, design patterns, UML class modeling, Java, Python, and modular component architecture.',
        'System Architect & Backend Engineer': 'Distributed systems, 4+1 architectural view, microservices, concurrency, SQL/NoSQL transactional semantics, and scalability.',
        'AI & Machine Learning Engineer': 'Machine learning algorithms, neural network paradigms, loss functions, feature engineering, and model training dynamics.',
        'DevOps, QA & Software Process Engineer': 'Testing hierarchies (unit, integration), Agile/Waterfall methodologies, SRS documentation, refactoring, and cryptographic security.',
        'Big Data & Cloud Data Engineer': 'HBase, Hadoop ecosystem, distributed HDFS storage, MapReduce, real-time streaming, and pipeline scalability.',
        'Full-Stack & System Fundamentals': 'Core computing principles, algorithms, data structures, caching, developer tooling, and API communication protocols.'
      };

      for (const [role, qList] of Object.entries(localCatalog)) {
        roles.push({
          role: role,
          question_count: qList.length,
          description: roleDescriptions[role] || 'Technical questions on core principles and real-world system implementations.'
        });
      }
      renderRoleCards(roles);
    } catch (e) {
      rolesGrid.innerHTML = `<p style="color:var(--danger)">Failed to load question catalog: ${e.message}</p>`;
    }
  }
}

function renderRoleCards(roles) {
  rolesGrid.innerHTML = "";
  roles.forEach(item => {
    const card = document.createElement("div");
    card.className = "role-card";
    card.innerHTML = `
      <div class="role-card-header">
        <h4>${item.role}</h4>
        <span class="role-count-pill">${item.question_count} Qs</span>
      </div>
      <p>${item.description}</p>
    `;

    card.addEventListener("click", () => {
      document.querySelectorAll(".role-card").forEach(c => c.classList.remove("selected"));
      card.classList.add("selected");
      selectedRole = item.role;
      startBtn.disabled = false;
    });

    rolesGrid.appendChild(card);
  });
}

// Speech to text
function initSpeechRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;

    recognition.onstart = () => {
      isRecording = true;
      micBtn.classList.add("recording");
      micText.textContent = "Listening...";
    };

    recognition.onresult = (event) => {
      let transcript = "";
      for (let i = event.resultIndex; i < event.results.length; ++i) {
        transcript += event.results[i][0].transcript;
      }
      candidateAnswerInput.value += " " + transcript;
      candidateAnswerInput.dispatchEvent(new Event("input"));
    };

    recognition.onerror = () => { stopRecording(); };
    recognition.onend = () => { stopRecording(); };

    micBtn.addEventListener("click", () => {
      if (!isRecording) {
        try { recognition.start(); } catch (e) {}
      } else {
        stopRecording();
      }
    });
  } else {
    micBtn.style.display = "none";
  }
}

function stopRecording() {
  isRecording = false;
  if (recognition) {
    try { recognition.stop(); } catch (e) {}
  }
  micBtn.classList.remove("recording");
  micText.textContent = "Speak";
}

// Start Interview Session
async function startInterview() {
  if (!selectedRole) return;
  const candidateName = document.getElementById("candidate-name").value.trim() || "Candidate";
  const numQuestions = parseInt(document.getElementById("question-count").value);

  startBtn.disabled = true;
  startBtn.textContent = "Initializing Session...";

  if (!isStaticMode) {
    try {
      const res = await fetch("/api/start-session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_name: candidateName,
          role: selectedRole,
          num_questions: numQuestions
        })
      });
      const data = await res.json();
      currentSession = {
        sessionId: data.session_id,
        role: data.role,
        candidateName: candidateName,
        totalQuestions: data.total_questions,
        currentIndex: data.current_index,
        evaluations: []
      };

      setupView.classList.add("hidden");
      interviewView.classList.remove("hidden");
      evalResultCard.classList.add("hidden");

      document.getElementById("active-role-badge").textContent = `Role: ${data.role}`;
      renderQuestion(data.question, 0, data.total_questions);
      startTimer();
      startBtn.disabled = false;
      startBtn.textContent = "Launch Technical Interview";
      return;
    } catch (e) {
      isStaticMode = true;
    }
  }

  // Client-side session setup (GitHub Pages mode)
  const pool = localCatalog[selectedRole] || [];
  const shuffled = [...pool].sort(() => 0.5 - Math.random());
  const selected = shuffled.slice(0, Math.min(numQuestions, pool.length));

  currentSession = {
    sessionId: "client_" + Date.now(),
    role: selectedRole,
    candidateName: candidateName,
    questions: selected,
    totalQuestions: selected.length,
    currentIndex: 0,
    evaluations: []
  };

  setupView.classList.add("hidden");
  interviewView.classList.remove("hidden");
  evalResultCard.classList.add("hidden");

  document.getElementById("active-role-badge").textContent = `Role: ${selectedRole}`;
  renderQuestion(selected[0].question, 0, selected.length);
  startTimer();
  startBtn.disabled = false;
  startBtn.textContent = "Launch Technical Interview";
}

function renderQuestion(questionText, index, total) {
  currentQuestionText.textContent = questionText;
  document.getElementById("question-progress-text").textContent = `Question ${index + 1} of ${total}`;
  const pct = ((index + 1) / total) * 100;
  document.getElementById("progress-bar-fill").style.width = `${pct}%`;

  candidateAnswerInput.value = "";
  candidateAnswerInput.disabled = false;
  submitAnswerBtn.disabled = false;
  wordCountBadge.textContent = "0 words";
  evalResultCard.classList.add("hidden");
}

function startTimer() {
  clearInterval(timerInterval);
  timerSeconds = 0;
  timerInterval = setInterval(() => {
    timerSeconds++;
    const mins = String(Math.floor(timerSeconds / 60)).padStart(2, "0");
    const secs = String(timerSeconds % 60).padStart(2, "0");
    document.getElementById("timer-display").textContent = `${mins}:${secs}`;
  }, 1000);
}

// Client-side evaluation helper for GitHub Pages
function evaluateClientSide(candidateAnswer, referenceAnswer) {
  const clean = (str) => str.toLowerCase().match(/\b[a-zA-Z0-9_\-\+]{3,}\b/g) || [];
  const refTokens = clean(referenceAnswer).filter(w => !STOP_WORDS.has(w));
  const candTokens = clean(candidateAnswer).filter(w => !STOP_WORDS.has(w));

  const refSet = new Set(refTokens);
  const candSet = new Set(candTokens);

  const hitKeywords = [...refSet].filter(x => candSet.has(x));
  const missedKeywords = [...refSet].filter(x => !candSet.has(x));

  const kwRecall = hitKeywords.length / Math.max(refSet.size, 1);

  // Term frequency cosine
  const vocab = Array.from(new Set([...refTokens, ...candTokens]));
  let dot = 0, normA = 0, normB = 0;
  vocab.forEach(term => {
    const a = refTokens.filter(t => t === term).length;
    const b = candTokens.filter(t => t === term).length;
    dot += a * b;
    normA += a * a;
    normB += b * b;
  });
  const cosSim = (normA > 0 && normB > 0) ? (dot / (Math.sqrt(normA) * Math.sqrt(normB))) : 0;

  const depthScore = Math.min(1.0, candTokens.length / Math.max(refTokens.length * 0.75, 5));
  let composite = (0.50 * cosSim + 0.30 * kwRecall + 0.20 * depthScore) * 100.0;
  composite = Math.round(Math.min(100, Math.max(0, composite)) * 10) / 10;

  let status, feedback;
  if (composite >= 75) {
    status = "STRONG PASS";
    feedback = "Excellent! Your response captures the critical architectural and algorithmic principles with high precision.";
  } else if (composite >= 60) {
    status = "PASS";
    feedback = "Good response! You addressed the main concepts accurately, though elaborating on specific edge cases would enhance completeness.";
  } else if (composite >= 40) {
    status = "NEEDS IMPROVEMENT";
    feedback = "Partially correct. You identified some related ideas, but missed crucial technical definitions or mechanisms.";
  } else {
    status = "INADEQUATE";
    feedback = "The answer diverged significantly from the expected technical definition. Review the benchmark reference answer below.";
  }

  return {
    semantic_score: Math.round(cosSim * 1000) / 10,
    keyword_recall: Math.round(kwRecall * 1000) / 10,
    depth_score: Math.round(depthScore * 1000) / 10,
    composite_score: composite,
    status: status,
    feedback: feedback,
    hit_keywords: hitKeywords.slice(0, 8),
    missed_keywords: missedKeywords.slice(0, 8),
    reference_answer: referenceAnswer
  };
}

// Submit Answer for AI Grading
async function submitAnswer() {
  const answer = candidateAnswerInput.value.trim();
  if (!answer) {
    if (!confirm("You haven't entered an answer yet. Submit anyway?")) return;
  }

  stopRecording();
  submitAnswerBtn.disabled = true;
  submitAnswerBtn.textContent = "Evaluating with AI...";
  candidateAnswerInput.disabled = true;

  if (!isStaticMode) {
    try {
      const res = await fetch("/api/evaluate-answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: currentSession.sessionId,
          question_idx: currentSession.currentIndex,
          candidate_answer: answer
        })
      });
      const data = await res.json();
      currentSession.lastEvalData = data;
      currentSession.evaluations.push({
        question: currentQuestionText.textContent,
        answer: answer,
        eval: data.evaluation
      });

      displayEvaluation(data.evaluation, data.has_next);
      return;
    } catch (err) {
      isStaticMode = true;
    }
  }

  // Client-side evaluation (GitHub Pages mode)
  const currentQ = currentSession.questions[currentSession.currentIndex];
  const evalResult = evaluateClientSide(answer, currentQ.answer);
  const nextIdx = currentSession.currentIndex + 1;
  const hasNext = nextIdx < currentSession.totalQuestions;

  currentSession.lastEvalData = {
    has_next: hasNext,
    next_index: nextIdx,
    next_question: hasNext ? currentSession.questions[nextIdx].question : null
  };

  currentSession.evaluations.push({
    question: currentQ.question,
    answer: answer,
    eval: evalResult
  });

  displayEvaluation(evalResult, hasNext);
}

function displayEvaluation(ev, hasNext) {
  evalResultCard.classList.remove("hidden");
  evalResultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });

  document.getElementById("eval-score-num").textContent = ev.composite_score;
  const statusBadge = document.getElementById("eval-status-badge");
  statusBadge.textContent = ev.status;
  statusBadge.className = "eval-status-badge " + getStatusClass(ev.status);

  document.getElementById("eval-feedback-text").textContent = ev.feedback;

  document.getElementById("semantic-score-val").textContent = `${ev.semantic_score}%`;
  document.getElementById("semantic-bar-fill").style.width = `${ev.semantic_score}%`;

  document.getElementById("keyword-score-val").textContent = `${ev.keyword_recall}%`;
  document.getElementById("keyword-bar-fill").style.width = `${ev.keyword_recall}%`;

  document.getElementById("depth-score-val").textContent = `${ev.depth_score}%`;
  document.getElementById("depth-bar-fill").style.width = `${ev.depth_score}%`;

  const hitList = document.getElementById("hit-keywords-list");
  hitList.innerHTML = "";
  if (ev.hit_keywords.length > 0) {
    ev.hit_keywords.forEach(kw => {
      const span = document.createElement("span");
      span.className = "badge-keyword badge-hit";
      span.textContent = kw;
      hitList.appendChild(span);
    });
  } else {
    hitList.innerHTML = `<span style="font-size:0.8rem;color:var(--text-muted)">None detected</span>`;
  }

  const missList = document.getElementById("missed-keywords-list");
  missList.innerHTML = "";
  if (ev.missed_keywords.length > 0) {
    ev.missed_keywords.forEach(kw => {
      const span = document.createElement("span");
      span.className = "badge-keyword badge-miss";
      span.textContent = kw;
      missList.appendChild(span);
    });
  } else {
    missList.innerHTML = `<span style="font-size:0.8rem;color:var(--text-muted)">All key concepts covered!</span>`;
  }

  document.getElementById("ref-answer-text").textContent = ev.reference_answer;
  nextQuestionBtn.textContent = hasNext ? "Next Question" : "View Final Scorecard";
}

function getStatusClass(status) {
  if (status.includes("STRONG")) return "status-strong-pass";
  if (status === "PASS") return "status-pass";
  if (status.includes("IMPROVE")) return "status-improve";
  return "status-fail";
}

function proceedNextQuestion() {
  const data = currentSession.lastEvalData;
  if (data.has_next) {
    currentSession.currentIndex = data.next_index;
    renderQuestion(data.next_question, data.next_index, currentSession.totalQuestions);
  } else {
    showFinalScorecard();
  }
}

// Final Scorecard
function showFinalScorecard() {
  clearInterval(timerInterval);
  interviewView.classList.add("hidden");
  scorecardView.classList.remove("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });

  const evals = currentSession.evaluations;
  const avg = evals.reduce((acc, curr) => acc + curr.eval.composite_score, 0) / evals.length;
  const finalScore = avg.toFixed(1);

  document.getElementById("final-composite-grade").textContent = `${finalScore} / 100`;
  document.getElementById("candidate-summary-meta").textContent = 
    `Candidate: ${currentSession.candidateName} | Target Role: ${currentSession.role} | Questions Completed: ${evals.length}`;

  const recTag = document.getElementById("final-hiring-recommendation");
  if (finalScore >= 80) {
    recTag.textContent = "STRONG HIRE RECOMMENDATION (Senior / Staff Level Proficiency)";
    recTag.style.background = "rgba(16, 185, 129, 0.2)";
    recTag.style.color = "#10b981";
  } else if (finalScore >= 65) {
    recTag.textContent = "HIRE RECOMMENDATION (Competent Professional Level)";
    recTag.style.background = "rgba(59, 130, 246, 0.2)";
    recTag.style.color = "#3b82f6";
  } else if (finalScore >= 50) {
    recTag.textContent = "POTENTIAL HIRE WITH RESERVATIONS (Needs Technical Coaching)";
    recTag.style.background = "rgba(245, 158, 11, 0.2)";
    recTag.style.color = "#f59e0b";
  } else {
    recTag.textContent = "NO HIRE / NOT READY (Fundamental Gaps Identified)";
    recTag.style.background = "rgba(239, 68, 68, 0.2)";
    recTag.style.color = "#ef4444";
  }

  const table = document.getElementById("questions-summary-table");
  table.innerHTML = "";
  evals.forEach((item, i) => {
    const row = document.createElement("div");
    row.className = "summary-row";
    row.innerHTML = `
      <div class="summary-q-text">
        <strong>Q${i+1}:</strong> ${item.question}
      </div>
      <div class="summary-score-pill">
        ${item.eval.composite_score} / 100
      </div>
    `;
    table.appendChild(row);
  });
}
