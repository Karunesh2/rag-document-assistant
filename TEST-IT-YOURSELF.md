# Test It Yourself — RAG Document Assistant (Windows)

Bro, one file does everything. No copy-paste loops.

## Your one step

Double-click **`Test-RAG-Project.bat`** in this folder, then press a key
whenever it says `Press any key to continue`.

It will create `.venv`, install requirements, run tests, run evaluation,
ask 3 sample questions, then open the demo website in your browser.
First run can take a few minutes (installing). Later runs are faster.
Nothing is uploaded, posted, or paid for — everything stays on your laptop.

## Exactly what correct looks like

### 1. Automated tests
Look for this line:

```
37 passed
```

### 2. Evaluation (60 questions)
Look for 3 lines like this (small number changes are okay):

```
tfidf-cosine           recall@1=0.9815 recall@3=1.0 ... refusal_accuracy=0.8333
lsa-embeddings         recall@1=0.9815 recall@3=1.0 ... refusal_accuracy=0.1667
hybrid-tfidf-lsa       recall@1=0.9815 recall@3=1.0 ... refusal_accuracy=0.1667
(60 questions: 54 answerable + 6 refusal checks)
```

Honest note: embeddings/hybrid refusal accuracy is low on this small corpus.
That is a real measured weakness, not a bug in your run. TF-IDF is the
default because it refuses safely.

### 3. Sample question 1 — RMIT credit points
Question: *How many credit points is the RMIT Master of Artificial Intelligence?*

Correct: answer contains **192 credit points**, citation
**`[rmit_master_ai_structure.md#0]`**, and at the end
**`refused: False`** (confidence around 0.42).

### 4. Sample question 2 — RMIT AI rules
Question: *Can I use AI to complete an RMIT assessment?*

Correct: citation **`[rmit_academic_integrity_ai.md#0]`**,
**`refused: False`**. The passage says AI must not complete an assessment
when not specifically allowed.

### 5. Sample question 3 — refusal (important)
Question: *What is the best recipe for sourdough bread?*

Correct: **"Insufficient evidence..."** and **`refused: True`**
(confidence around 0.09). This is the project working correctly — it must
refuse instead of guessing.

### 6. Demo website
Browser opens **http://127.0.0.1:8000/**. Check:
- Top line shows retriever, documents, chunks.
- Click each sample question button — answer, citations, confidence appear.
- The sourdough button shows a red refusal box. Correct.
- Type your own question, e.g. *What is data leakage?* — citation should be
  from `[ml_evaluation.md#...]`.

To stop the demo: go to the black command window and press **Ctrl+C**.

## If something fails

Do not try random fixes. Take a screenshot of the error text in the black
window and send it to Broski. One screenshot is enough.

Common one: "Python was not found" → install Python 3.10+ from
python.org, tick **"Add python.exe to PATH"**, then double-click the
`.bat` file again.
