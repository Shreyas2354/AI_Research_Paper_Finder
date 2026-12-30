<div align="center">

# 📚 AI Research Paper Finder

### Find research papers by *meaning*, not just keywords.

**🚀 [Live Demo](https://ai-research-paper-finder-shreyas.streamlit.app/)**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20index-FAISS-0467DF)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-641F2A)
![Papers](https://img.shields.io/badge/Dataset-1%2C894%20arXiv%20papers-7E8174)
![Queries](https://img.shields.io/badge/Evaluated%20on-15%20queries-C9B99A)

**Semantic search · FAISS + ChromaDB · BM25 · Rank fusion · Reranking · Measured results**

[Highlights](#-results-at-a-glance) · [Quick start](#-quick-start) · [How it works](#-how-it-works) · [Try these searches](#-try-these-searches) · [Evaluation](#-evaluation) · [FAQ](#-faq)

</div>

---

## ✨ What is this?

Type a research topic in plain language. The app finds papers that **mean the same thing**, even when they use different words.

> 🔎 **You search:** `deep learning for medical image diagnosis`
> 📄 **You get:** papers on chest X-ray classification, tumor segmentation, retinal disease grading and more. Many of them don't contain your exact words.

<p align="center">
  <img src="docs/screenshots/home.png" alt="Home page" width="900">
  <br><sub><b>Home page: type a topic or pick a popular search</b></sub>
</p>

The project runs the **same search on two vector engines (FAISS and ChromaDB)**, compares them, and **combines their rankings** into one clean list. It also tests keyword search (BM25) and cross-encoder reranking, and **measures which approach works best** on a labeled test set.

---

## 🏆 Results at a glance

| 📦 Dataset | 🧪 Evaluation | 🥇 Best quality | ⚡ Fastest |
|:---:|:---:|:---:|:---:|
| **1,894** real arXiv papers, 2019–2026 | **15** queries, hand-labeled | FAISS, ChromaDB and their RRF fusion (Precision@5 **0.613**, MRR **0.900**) | BM25 keyword search (**8.2 ms**) |

> 💡 **Main finding:** on this dataset, plain semantic search was as good as every more complex method I tried. Adding keyword search or a cross-encoder reranker didn't improve the top 5, and reranking was about **100× slower**. [See the full results ↓](#-evaluation)

---

## 🧰 Features

- [x] 🧠 **Semantic search** with sentence embeddings (`all-MiniLM-L6-v2`)
- [x] ⚡ **FAISS** exact inner-product search on normalized vectors
- [x] 🗄️ **ChromaDB** persistent vector collection with metadata
- [x] 🔀 **Combined results** using Reciprocal Rank Fusion (FAISS + ChromaDB)
- [x] 🏷️ **Source badges**: *Found by both*, *FAISS* or *ChromaDB*
- [x] 🎚️ **Filters** by year range and category, plus **sorting** and **pagination**
- [x] 📄 **Paper detail page** with abstract, source link and related papers
- [x] 🕘 **Search history** and 📊 **analytics page**
- [x] 🔬 **FAISS vs ChromaDB comparison** with Overlap@5
- [x] 🔤 **BM25 keyword search** (built in `src/hybrid_search.py`, no extra package)
- [x] 🎯 **Cross-encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- [x] 📏 **Evaluation script**: Precision@5, Recall@5, MRR and response time
- [x] 🌙 Light / dark theme toggle
- [ ] 🔌 Show BM25 and reranking as options in the app UI
- [ ] 🤖 LLM paper summaries and literature review generation

<p align="center">
  <img src="docs/screenshots/details.png" alt="Paper details page" width="900">
  <br><sub><b>Paper details: abstract, source link, scores and related papers</b></sub>
</p>

---

## 🧠 How it works

```mermaid
flowchart TD
    A["📄 Papers CSV<br/>title, abstract, authors, year, url"] --> B["🧹 Preprocess<br/>title + abstract"]
    B --> C["🧠 Sentence Transformer<br/>all-MiniLM-L6-v2"]
    C --> D[("⚡ FAISS")]
    C --> E[("🗄️ ChromaDB")]
    B --> G[("🔤 BM25 index")]

    Q["🔎 Your query"] --> H["Search every engine"]
    H --> D
    H --> E
    H --> G

    D --> I["Ranked lists"]
    E --> I
    G --> I
    I --> J["🔀 Reciprocal Rank Fusion"]
    J --> K{"Rerank?"}
    K -- yes --> L["🎯 Cross-encoder"]
    K -- no --> M["📚 Final ranked papers"]
    L --> M
```

<details>
<summary><b>🔀 How are the engines combined? (click to expand)</b></summary>

<br>

FAISS reports **similarity** (higher is better), ChromaDB reports **distance** (lower is better) and BM25 reports its own score. These can't be added together, so the app uses only each paper's **rank** in each list:

```
RRF score = 1 / (60 + rank in FAISS)  +  1 / (60 + rank in ChromaDB)  [ + 1 / (60 + rank in BM25) ]
```

An engine that didn't find the paper adds nothing, so papers found by several engines rise to the top.

| Paper | FAISS rank | ChromaDB rank | RRF score |
|---|:---:|:---:|:---:|
| A | 1 | 3 | 1/61 + 1/63 = **0.0323** |
| B | 2 | 1 | 1/62 + 1/61 = **0.0325** ← wins |
| C | 3 | not found | 1/63 = **0.0159** |

The **Relevance** value on each result card rescales this score so `1.00` means "ranked first by every engine".

</details>

<p align="center">
  <img src="docs/screenshots/results.png" alt="Combined search results" width="900">
  <br><sub><b>Combined results: source badges, Relevance score, filters and sorting</b></sub>
</p>

<details>
<summary><b>📖 The search methods in plain English</b></summary>

<br>

- **Semantic search (FAISS / ChromaDB):** turns text into vectors, so papers with similar *meaning* sit close together even with different words.
- **BM25:** a classic keyword method that rewards papers containing the query's important words.
- **RRF:** merges ranked lists using positions only.
- **Cross-encoder:** reads the query and one paper together and re-scores it. It can only reorder papers that were already retrieved, and it's slow.

</details>

---

## 🚀 Quick start

<details open>
<summary><b>1️⃣ Install</b></summary>

```bash
cd AI_Research_Paper_Finder

python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

> Streamlit **1.39 or newer** is required.

</details>

<details>
<summary><b>2️⃣ Add the dataset</b></summary>

Put a CSV at `data/research_papers.csv` with these columns:

`paper_id, title, abstract, authors, year, category, url`

To download real arXiv papers (about 2,000, spread over 2019–2026):

```bash
python build_dataset.py
```

</details>

<details>
<summary><b>3️⃣ Create embeddings and the ChromaDB collection</b></summary>

```bash
python src/embedding_model.py     # saves embeddings/paper_embeddings.npy
python src/chroma_search.py       # builds the ChromaDB collection in chroma_db/
```

</details>

<details open>
<summary><b>4️⃣ Run the app</b></summary>

```bash
streamlit run app.py
```

Open the address shown in the terminal, usually **http://localhost:8501**.

</details>

<details>
<summary><b>5️⃣ (Optional) Re-run the evaluation</b></summary>

```bash
python src/evaluation.py template   # creates data/eval_labels.csv
# open the CSV and mark each paper: 1 = relevant, 0 = not relevant
python src/evaluation.py score      # prints the table, saves a CSV and a chart
```

Queries are read from `data/eval_queries.txt`. The first run downloads the embedding and reranker models, so it needs internet once.

</details>

---

## 💡 Try these searches

This is a **topic search**, not a question-answering bot. It returns papers *about* your topic and doesn't write an answer. Phrase queries the way an abstract would.

| ❌ Avoid | ✅ Ask this instead |
|---|---|
| What is the difference between CNN and RNN? | CNN-LSTM hybrid model for time series forecasting |
| Explain the working of a Transformer | Transformer architecture for language understanding |
| Advantages of CNN over traditional ML | convolutional neural networks for medical image classification |
| What is supervised learning? | self-supervised representation learning |

<details>
<summary><b>📋 The 15 queries used in the evaluation</b></summary>

<br>

1. deep learning for medical image diagnosis
2. protein structure prediction
3. real-time object detection
4. image super-resolution and denoising
5. large language models for question answering
6. reducing hallucination in language models
7. retrieval-augmented generation
8. Transformer architecture for language understanding
9. semantic search using dense embeddings
10. defending neural networks against adversarial attacks
11. malware and intrusion detection with machine learning
12. federated learning with privacy guarantees
13. robot grasping and manipulation
14. self-supervised representation learning
15. uncertainty estimation in neural networks

More ideas are in [`data/all_queries.txt`](data/all_queries.txt).

</details>

> 💬 **Tip:** Keep queries to 3–8 words. Combining two ideas, such as *"federated learning for medical imaging"*, shows semantic search at its best.

---

## 📦 Dataset

Real paper metadata from [arXiv](https://arxiv.org), with no missing values and no duplicate titles.

| | |
|---|---|
| **Papers** | 1,894 |
| **Years** | 2019 – 2026 (about 230–250 per year) |
| **Abstract length** | 60 – 314 words, average 181 |
| **Authors per paper** | about 5 on average |
| **Fields** | `paper_id`, `title`, `abstract`, `authors`, `year`, `category`, `url` |

<p align="center">
  <img src="docs/screenshots/analytics.png" alt="Analytics page" width="900">
  <br><sub><b>Analytics page: dataset size, publication trend and top categories, calculated live</b></sub>
</p>

<details>
<summary><b>📊 Papers per category and per year</b></summary>

<br>

| Category | Papers |
|---|:---:|
| Computer Vision | 200 |
| Natural Language Processing | 200 |
| Machine Learning | 200 |
| Information Retrieval | 200 |
| Cryptography and Security | 200 |
| Robotics | 200 |
| Image and Video Processing | 200 |
| Quantitative Biology | 200 |
| Statistics – Machine Learning | 172 |
| Artificial Intelligence | 122 |

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Papers | 233 | 229 | 232 | 233 | 234 | 237 | 246 | 250 |

</details>

Only metadata and abstracts are stored. Each result links to the original paper for the full text.

---

## 📊 Evaluation

Agreement between engines isn't accuracy, so I measured retrieval quality against **hand-labeled relevant papers**.

**Setup:** 15 queries · candidates pooled from the top 10 of every method · each paper labeled relevant (1) or not (0) · metrics computed on the top 5.

### Results

| Method | Precision@5 | Recall@5 | MRR | Avg time |
|---|:---:|:---:|:---:|:---:|
| **FAISS** | **0.613** | **0.472** | **0.900** | 30.7 ms |
| **ChromaDB** | **0.613** | **0.472** | **0.900** | 59.0 ms |
| BM25 (keywords) | 0.520 | 0.393 | 0.822 | **8.2 ms** |
| **FAISS + ChromaDB (RRF)** | **0.613** | **0.472** | **0.900** | 54.3 ms |
| Hybrid: FAISS + ChromaDB + BM25 | 0.587 | 0.444 | 0.867 | 73.9 ms |
| Hybrid + Rerank | **0.613** | 0.444 | 0.876 | 3,164.3 ms |

<p align="center">
  <img src="data/eval_results.png" alt="Retrieval quality by method" width="800">
  <br><sub><b>Precision@5, Recall@5 and MRR for each method (made by python src/evaluation.py score)</b></sub>
</p>

<details open>
<summary><b>📈 Precision@5 at a glance</b></summary>

```
FAISS                              ██████░░░░  0.613
ChromaDB                           ██████░░░░  0.613
BM25 (keywords)                    █████░░░░░  0.520
FAISS + ChromaDB (RRF)             ██████░░░░  0.613
Hybrid: FAISS + ChromaDB + BM25    ██████░░░░  0.587
Hybrid + Rerank                    ██████░░░░  0.613
```

</details>

### 🔍 What the results show

1. **FAISS and ChromaDB score exactly the same.** They search the *same embeddings*, so they rank papers almost identically. ChromaDB was about 1.9× slower here (59.0 ms vs 30.7 ms).
2. **Fusing FAISS and ChromaDB doesn't change quality** (0.613, same as each alone), because the two lists are nearly identical. The combined list is still useful because it shows which engine found each paper.
3. **Keyword search alone is weaker** (Precision@5 0.520, about 7 fewer relevant papers than FAISS across the 75 result slots) but is the fastest at 8.2 ms.
4. **Adding BM25 to the fusion didn't help.** Precision@5 dipped from 0.613 to 0.587, which is 2 fewer relevant papers out of 75. The test queries are written as topics, so meaning-based search already matches them well.
5. **The cross-encoder didn't improve the top 5.** Precision@5 stayed at 0.613 while Recall@5 and MRR dipped slightly, and it was about **103× slower** than FAISS (3.2 s vs 31 ms), so it isn't worth the cost on this dataset.

**Conclusion:** for this project, **semantic search (FAISS, with ChromaDB for metadata and filtering) is the best trade-off between quality and speed**. The combined FAISS + ChromaDB list matches it while adding transparency.

<details>
<summary><b>⚠️ How far can these numbers be trusted?</b></summary>

<br>

- **Small test set:** 15 queries and 75 result slots. A difference of one or two papers (for example 0.613 vs 0.587) is within labeling noise, so read it as "about the same" rather than a clear win.
- **Pooled labels:** only papers retrieved by at least one method were labeled, so Recall is measured against that pool, not against every relevant paper in the dataset.
- **One labeler:** relevance judgments were made by hand and are somewhat subjective.
- **Topic-style queries:** the queries are topics, not questions. Keyword search and reranking might help more on other query styles.
- **Timing:** milliseconds were measured on one Windows laptop and will vary on other machines.

</details>

<details>
<summary><b>🖥️ Raw output from <code>python src/evaluation.py score</code></b></summary>

<br>

```text
Evaluated 15 queries with at least one relevant paper:

                         Method  Precision@5  Recall@5   MRR  Avg time (ms)  Queries
                          FAISS        0.613     0.472 0.900           30.7       15
                       ChromaDB        0.613     0.472 0.900           59.0       15
                BM25 (keywords)        0.520     0.393 0.822            8.2       15
         FAISS + ChromaDB (RRF)        0.613     0.472 0.900           54.3       15
Hybrid: FAISS + ChromaDB + BM25        0.587     0.444 0.867           73.9       15
                Hybrid + Rerank        0.613     0.444 0.876         3164.3       15
```

Results are saved to `data/eval_results.csv` and the chart to `data/eval_results.png`.

</details>

---

## 🆚 FAISS vs ChromaDB

| | ⚡ FAISS | 🗄️ ChromaDB |
|---|---|---|
| Stores | Vectors only | Vectors, text and metadata |
| Metadata | Needs a separate mapping | Built in, with filtering |
| Score | Similarity (higher = better) | Distance (lower = better) |
| Measured quality | Precision@5 0.613 · MRR 0.900 | Precision@5 0.613 · MRR 0.900 |
| Measured speed | 30.7 ms | 59.0 ms |
| Best for | Fast search, testing index types | Filtering by year or category |

---

## 🗂️ Project structure

```
AI_Research_Paper_Finder/
├── app.py                      # Streamlit app (UI + search flow)
├── build_dataset.py            # Downloads real papers from arXiv
├── requirements.txt
├── .streamlit/config.toml      # Burgundy / cream / sage theme
├── assets/hero.png             # (optional) your own home-page picture
├── data/
│   ├── research_papers.csv     # the dataset (1,894 papers)
│   ├── eval_queries.txt        # the 15 evaluation queries
│   ├── all_queries.txt         # more example queries for demos
│   ├── eval_labels.csv         # hand-labeled relevance judgments
│   ├── eval_results.csv        # evaluation results table
│   └── eval_results.png        # evaluation chart
├── embeddings/
│   └── paper_embeddings.npy    # cached vectors
├── chroma_db/                  # persistent ChromaDB data
└── src/
    ├── data_loader.py
    ├── preprocessing.py        # builds title + abstract text
    ├── embedding_model.py
    ├── faiss_search.py         # FAISS index and search
    ├── chroma_search.py        # ChromaDB collection and search
    ├── hybrid_search.py        # BM25, rank fusion, cross-encoder reranking
    └── evaluation.py           # Precision@5, Recall@5, MRR
```

---

## 🛠️ Tech stack

| Layer | Tool |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector index | FAISS |
| Vector database | ChromaDB |
| Keyword search | BM25 (implemented in `hybrid_search.py`) |
| Reranking | Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Data | Pandas, NumPy |
| UI | Streamlit |
| Charts | Inline SVG in the app, Matplotlib in the evaluation script |

---

## ❓ FAQ

<details>
<summary><b>Why are some results not exactly what I asked for?</b></summary>

<br>

The app can only return papers that exist in the dataset. With about 1,900 papers, some topics have only a few. For comparison questions like *"CNN vs RNN"*, no paper in the dataset directly compares them, so the app returns the closest topics. Rephrase the query as a topic, or expand the dataset.

</details>

<details>
<summary><b>Why do FAISS and ChromaDB return the same papers?</b></summary>

<br>

Both search the same embeddings, so their rankings are nearly identical. That's why their scores in the evaluation match exactly, and why **Overlap@5** is usually 5 of 5. High overlap shows the engines agree. It does **not** prove the results are relevant, which is why the project also measures Precision@5.

</details>

<details>
<summary><b>Why does ChromaDB show a distance like 1.06 when FAISS shows 0.47?</b></summary>

<br>

ChromaDB uses **squared L2 distance** by default. For normalized vectors it equals `2 × (1 − cosine similarity)`, so a similarity of 0.4699 becomes `2 × 0.5301 = 1.0602`. The ranking is the same. To get plain cosine distance, create the collection with `metadata={"hnsw:space": "cosine"}`.

</details>

<details>
<summary><b>Why didn't hybrid search or reranking improve the results?</b></summary>

<br>

Hybrid search and reranking help most when the first-stage results miss good papers or the queries are keyword-heavy or ambiguous. Here the queries are clear topics and the embedding model already matches them well. A cross-encoder can only reorder papers that were already retrieved, so it can't fix a missing paper.

</details>

<details>
<summary><b>Do I need the full PDFs?</b></summary>

<br>

No. Search runs on the title and abstract. Each result links to the original paper for the full text.

</details>

<details>
<summary><b>The first run is slow or fails to download a model.</b></summary>

<br>

The embedding model and the reranker download from Hugging Face the first time they run, so the first run needs internet. After that they're cached locally. A warning about unauthenticated requests is harmless; setting an `HF_TOKEN` only raises download limits.

</details>

---

## ⚠️ Limitations

- Search quality depends on dataset coverage. A relevant paper can't be returned if it isn't in the dataset.
- The app finds papers about a topic. It doesn't answer questions or compare concepts.
- FAISS and ChromaDB use the same embeddings, so they rarely disagree.
- The evaluation uses 15 queries and one labeler, so small differences between methods aren't conclusive.
- Cross-encoder reranking adds roughly 3 seconds per search on a laptop.

## 🗺️ Roadmap

- [ ] Show BM25 and reranking as options in the app UI
- [ ] Expand the dataset with comparison and survey papers
- [ ] Grow the labeled evaluation set beyond 15 queries
- [ ] Add LLM summaries of selected papers
- [ ] Let users upload their own papers
- [ ] Generate a short literature review from selected papers

---

## 🙏 Acknowledgements

Paper metadata comes from [arXiv](https://arxiv.org). Thank you to arXiv for use of its open access interoperability. This project isn't affiliated with arXiv.

Built with [Sentence Transformers](https://www.sbert.net), [FAISS](https://github.com/facebookresearch/faiss), [ChromaDB](https://www.trychroma.com) and [Streamlit](https://streamlit.io).

<div align="center">

**Made by Shreyas** · Academic project on semantic search and vector databases

</div>
