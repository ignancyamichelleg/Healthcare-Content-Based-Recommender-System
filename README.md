# Healthcare Content-Based Recommender System
## Using Natural Language Processing and Machine Learning
### Final Project Report
### Group 1 - DTI5125
### University of Ottawa — Data Science Applications
### Instructor: Prof. Arya Rahgozar

---

## Group Members

| Student Name | Student ID |
|---|---|
| Ignancya Michelle George | 300460808 |
| Mamoona Zafar | 300504448 |
| Juan Sebastian Ramirez Acuna | 300459414 |

---

## Project Overview

This project implements a Healthcare Content-Based Recommender System that accepts plain-language symptom descriptions, disease names, or clinical keywords and returns relevant research paper abstracts from a curated corpus. The system is built entirely in Python and runs as a sequential Jupyter notebook.

Data is collected from the NCBI PubMed API across 15 disease categories, stored in a SQLite database, preprocessed, and represented using five distinct feature engineering methods. Machine learning models for clustering and classification are trained on these representations. A RAG-style chatbot query interface combines TF-IDF cosine similarity retrieval with symptom-rule boosting to return the top-5 most relevant papers for a given query.

---

## Disease Categories

| Label | Disease |
|---|---|
| a | Type 2 Diabetes |
| b | Hypothyroidism |
| c | Osteoporosis |
| d | PCOS |
| e | Cushing Disease |
| f | Metabolic Syndrome |
| g | Hashimoto's Thyroiditis |
| h | Adrenal Insufficiency |
| i | Chronic Kidney Disease |
| j | Obesity |
| k | Vitamin D Deficiency |
| l | Iron Deficiency Anemia |
| m | Lupus (SLE) |
| n | Rheumatoid Arthritis |
| o | Fibromyalgia |

---

## Notebook Structure

The notebook must be run sequentially from the first cell to the last. Each section depends on variables produced by the preceding section.

| Cell | Section | Description |
|---|---|---|
| 0 | Installation | pip install for gensim, scispacy, en_core_sci_lg, scikit-surprise |
| 1-2 | Imports | All library imports, SEED=42, model load (en_core_sci_lg) |
| 3-4 | Data Collection | PubMed Entrez API fetch — 300 abstracts per label, 4,500 total |
| 5-6 | Database Setup | SQLite healthcare_crs.db — tables: papers, entities, ratings |
| 7-8 | Preprocessing | clean_text(): lowercase, strip punctuation, stopword removal, lemmatize |
| 9-10 | NER | scispaCy en_core_sci_lg — entity extraction with noise blocklist |
| 11-12 | Feature Engineering | BoW, TF-IDF, LDA (15 topics), Doc2Vec, Enriched TF-IDF |
| 13-14 | Clustering | K-Means on all five representations — Silhouette, ARI, UMAP plot |
| 15-17 | Classification | Logistic Regression, Linear SVM, Random Forest, Gradient Boosting — 5-fold CV F1 |
| 18-20 | Recommender Engine | Content-based cosine similarity + Surprise SVD collaborative filtering |
| 21-22 | Hybrid Comparison | Side-by-side comparison of CF and content-based recommendations |
| 23-24 | Chatbot Interface | RAG-style query_crs() with SYMPTOM_RULES boosting |
| 25-28 | System Evaluation | Precision@5, Recall@5, MRR, Top-1 domain accuracy on 10 test queries |
| 29-30 | Visualizations | Dataset distribution, classification F1, confusion matrix, retrieval metrics |
| 31 | Export | Save models, vectorizers, and matrices to streamlit_export/ |

---

## Installation

Run Cell 0 before any other cell. Restart the Colab session after Cell 0 completes before proceeding to Cell 1.

```
!pip install gensim
!pip install -U scispacy
!pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
!pip install scikit-surprise
```

The scispaCy model download is approximately 530 MB.

---

## Execution Instructions

1. Run Cell 0. Restart the Colab session after it completes.
2. Run Cells 1 and 2. Confirm the message "All libraries imported successfully." is printed.
3. Run Section 1 (Data Collection). This cell makes repeated HTTP requests to the PubMed API. Expected runtime is 30 to 45 minutes. Do not interrupt this cell once it has started.
4. Run Section 2 (Database Setup). Creates healthcare_crs.db with three tables.
5. Run Section 3 (Preprocessing). Applies clean_text() to all 4,500 abstracts and writes cleaned_text back to the database.
6. Run Section 4 (NER). Runs en_core_sci_lg over all abstracts. Expected runtime is 5 to 10 minutes.
7. Run Section 5 (Feature Engineering). Builds X_bow, X_tfidf, X_lda, X_d2v, and X_enriched. All five are loaded into the feature_map dictionary.
8. Run Sections 6 through 14 sequentially.
9. Run the final Export cell to serialize models and matrices to the streamlit_export/ directory.

---

## Data

| Parameter | Value |
|---|---|
| Source | NCBI PubMed via Entrez E-Utilities API (esearch + efetch) |
| Records per disease | 300 abstracts (TARGET_PER_LABEL = 300) |
| Total records | 4,500 |
| Year range | 2010 to 2026 (YEAR_RANGE filter) |
| Document length | 130 to 150 words (MIN_WORDS=130, MAX_WORDS=150) |
| Deduplication | Global PMID set — no abstract appears under more than one label |
| Database | SQLite — healthcare_crs.db |
| Tables | papers (text + metadata), entities (NER output), ratings (CF ratings) |
| CSV export | Research_Papers_MainFile.csv — written after Section 1 completes |

---

## Feature Engineering

| Variable | Method | Shape | Sparse |
|---|---|---|---|
| X_bow | CountVectorizer, max_features=1000 | (4500, 1000) | Yes |
| X_tfidf | TfidfVectorizer, max_features=1000 | (4500, 1000) | Yes |
| X_lda | LatentDirichletAllocation, n_components=15, max_iter=20 | (4500, 15) | No |
| X_d2v | Doc2Vec, vector_size=100, window=5, epochs=20 | (4500, 100) | No |
| X_enriched | hstack([X_tfidf, X_entity]) | (4500, 1300) | Yes |

All five matrices are available through the feature_map dictionary.

---

## Named Entity Recognition

Model: en_core_sci_lg (scispaCy large general biomedical model, v0.5.4)

The NER output is not used as a feature matrix. It serves two purposes:

- Enrichment: entity strings per paper are stored in entity_text and used to build a secondary TF-IDF matrix (X_entity), which is concatenated with X_tfidf to form X_enriched.
- Explainability: extracted entities are stored in the entities table and surfaced in the chatbot response as matched conditions.

A noise blocklist (NOISE_ENTITIES) removes generic terms such as patients, study, risk, levels, and results. Entities are deduplicated within each document before storage.

---

## Backend Module (crs_backend.py)

The backend module serves as the computational engine for the Healthcare Literature Chatbot. It utilizes a content-based filtering approach to map user symptoms to biomedical literature by processing the curated dataset of research papers.

### Data Processing and Asset Loading

The system initializes by loading serialized machine learning models and datasets from the streamlit_export/ directory:

- **Dataframes:** Loads paper metadata and display information (papers.csv, papers_display.csv).
- **Vectorizers:** Utilizes pre-trained TF-IDF and entity vectorizers to transform text into numerical representations.
- **Knowledge Base:** Integrates a JSON-based symptom rule set (symptom_rules.json) to facilitate clinical term matching.

### Feature Engineering Strategy

The recommender employs a hybrid feature space:

- **TF-IDF Vectorization:** Captures the semantic context of the user query.
- **Entity Extraction:** Uses rule-based logic to identify specific biomedical terms from the query based on predefined symptom rules.
- **Feature Fusion:** Combines these vectors into an enriched sparse matrix (X_enriched) to improve retrieval precision.

### Scoring and Recommendation Logic

- **Cosine Similarity:** Calculates the base relevance between the query and the paper corpus in the enriched feature space.
- **Symptom Boosting:** Applies a weighted boost (alpha = 0.50) to similarity scores when specific symptom matches are detected for a given disease category.
- **Domain Inference:** Predicts the most likely disease domain by aggregating weighted votes from the top-k results and matched symptoms.

---

## Frontend Application (app.py)

The frontend module provides an interactive Streamlit interface for users to engage with the healthcare literature retrieval system. It is designed to collect user health data and present research findings in an accessible format.

### User Input Interface

The application features a structured form to gather comprehensive query data:

- **Demographics:** Inputs for name, age, and sex/gender.
- **Qualitative Data:** Text areas for describing primary symptoms and additional medical concerns.
- **Query Construction:** A helper function aggregates these inputs into a formatted string for backend processing.

### Analysis and Visualization

Upon submission, the interface provides several layers of feedback:

- **Disease Domain Prediction:** Highlights the inferred disease category identified by the backend.
- **Match Transparency:** Lists specific biomedical entities and symptoms detected within the user's query.
- **Result Display:** Presents the top five relevant papers within expandable sections, including the title, disease category, similarity score, and a brief explanation for the retrieval.

### Usage and Safety

- **Environment:** The application requires a Python environment with Streamlit and the associated backend dependencies.
- **Disclaimer:** A prominent warning is included to clarify that the tool is for academic and literature retrieval purposes only and does not provide medical diagnoses.

---

## Classification Results

Four classifiers evaluated using 5-fold cross-validation. Metric: macro-averaged F1 score.

| Classifier | BoW | TF-IDF | LDA | Doc2Vec | Enriched |
|---|---|---|---|---|---|
| Logistic Regression | 0.699 | 0.754 | 0.258 | 0.557 | 0.782 |
| Linear SVM | 0.643 | 0.733 | 0.281 | 0.561 | 0.764 |
| Random Forest | 0.804 | 0.801 | 0.275 | 0.477 | 0.811 |
| Gradient Boosting | 0.806 | 0.793 | 0.311 | 0.462 | 0.799 |

Random Forest on the Enriched representation achieves the highest macro-F1 of 0.811.

---

## Chatbot Query Interface

Function: query_crs(query, top_k=5)

Defined in Cell 23. The pipeline inside query_crs() is:

1. Apply clean_text() to the user query.
2. Match query tokens against SYMPTOM_RULES to identify candidate disease labels.
3. Extract biomedical entities from the raw query using the loaded nlp model.
4. Vectorize the query using tfidf_vectorizer and entity_tfidf_vectorizer.
5. Compute cosine_similarity between the query vector and X_enriched.
6. Apply a boost score to papers whose disease label matches detected symptom rules.
7. Sort by combined score and return top-k papers.
8. Display via show_chatbot_response() — title, disease, similarity score, matched entities.

Test queries used in Cell 24:

```
"fatigue weight gain cold intolerance"
"thirst frequent urination blurred vision fatigue"
"irregular periods acne infertility insulin resistance"
"bone pain fracture low bone density"
"joint pain morning stiffness inflammation"
"fatigue pallor shortness of breath iron deficiency"
```

---

## System Evaluation

Defined in Cell 25. Ten labelled queries with known ground-truth disease labels.

| Metric | Description |
|---|---|
| Top-1 Accuracy | Whether the predicted domain matches the query ground-truth label |
| Precision@5 | Proportion of top-5 returned papers belonging to the correct disease category |
| Recall@5 | Proportion of relevant papers retrieved within the top-5 results |
| MRR | Mean Reciprocal Rank of the first correctly labeled paper in the result list |

Best and worst performing queries are shown in Cell 26. Query-level Precision@5 is plotted in Cell 27. Summary metrics are plotted in Cell 28.

---

## Output Files

| File | Location | Description |
|---|---|---|
| healthcare_crs.db | Working directory | SQLite database — papers, entities, ratings tables |
| Research_Papers_MainFile.csv | Working directory | Raw collected abstracts |
| papers.csv | streamlit_export/ | Full papers DataFrame |
| papers_display.csv | streamlit_export/ | Display DataFrame (id, pmid, title, label, disease, year, cleaned_text, entity_text, entity_explanation) |
| X_tfidf.npz | streamlit_export/ | Sparse TF-IDF feature matrix |
| X_entity.npz | streamlit_export/ | Sparse entity TF-IDF feature matrix |
| X_enriched.npz | streamlit_export/ | Sparse enriched feature matrix |
| tfidf_vectorizer.joblib | streamlit_export/ | Fitted TfidfVectorizer |
| entity_vectorizer.joblib | streamlit_export/ | Fitted entity TfidfVectorizer |

---

## Clustering

Defined in Cell 14. K-Means is applied to all five feature representations.

```
KMeans(n_clusters=15, random_state=42, n_init=10)
```

Evaluation metrics computed per representation:

- Silhouette Score — silhouette_score(X_dense, labels, sample_size=500)
- Adjusted Rand Index — adjusted_rand_score(df['label'], labels)

Visualization: UMAP projection of the Enriched TF-IDF representation plotted as a scatter plot colored by disease label. Produced using umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1).

A ROC curve is also generated in Cell 14 using Logistic Regression on an 80/20 train-test split of the Enriched features.

---

## Classification

Defined in Cells 15 to 17. Four classifiers are trained and evaluated across all five feature representations using StratifiedKFold cross-validation with cv=5.

| Classifier | Parameters |
|---|---|
| Logistic Regression | max_iter=1000, C=1.0 |
| Linear SVM | max_iter=2000 |
| Random Forest | n_estimators=200, random_state=42 |
| Gradient Boosting | n_estimators=100, random_state=42 |

Scoring metric: f1_macro. Results are stored in f1_scores_df and plotted as a grouped bar chart with error bars in Cell 17.

---

## Recommender Engine

Defined in Cells 18 to 20.

### Content-Based Filtering

Function: recommend_papers(query_pmid, feature_matrix, df, top_k=5)

Computes cosine_similarity between the paper at query_pmid and all other papers in the feature matrix. Returns the top-k most similar papers by similarity score. Uses the tfidf feature matrix by default.

### Collaborative Filtering

Library: scikit-surprise — Algorithm: SVD

The ratings table in the database is empty by default. A dummy ratings DataFrame is created at runtime for demonstration purposes:

```
user_A rated df['pmid'].iloc[0] → 5.0
user_A rated df['pmid'].iloc[1] → 4.0
user_B rated df['pmid'].iloc[0] → 3.0
user_B rated df['pmid'].iloc[2] → 5.0
```

Reader rating scale: (1, 5). cross_validate is run with measures=['RMSE', 'MAE'], cv=5 before the final model is trained on the full dataset using data.build_full_trainset().

---

## Hybrid Comparison

Defined in Cell 22. The SVD model is trained on the full dataset and used to generate top-5 predictions for user_A on all unrated papers. Content-based recommendations are generated using recommend_papers() on the paper user_A rated 5.0. Both result sets are displayed side by side for comparison.

---

## Known Limitations

- The collaborative filtering component uses simulated dummy ratings. The ratings table in the database is empty by default. The SVD results demonstrate the implementation but do not reflect genuine user preferences.
- en_core_sci_lg produces a single general ENTITY label rather than typed DISEASE or CHEMICAL labels. A keyword-based post-hoc classifier assigns typed labels where needed.
- Abstracts are truncated to MAX_WORDS=150. Information in the latter portion of longer abstracts is not captured.
- PubMed queries use Boolean synonym expansion but may not cover all terminology variants.
- The SYMPTOM_RULES dictionary covers only the 15 disease labels in the corpus. Queries describing conditions outside these categories will not be boosted.
