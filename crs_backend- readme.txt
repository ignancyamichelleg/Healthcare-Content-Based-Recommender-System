Healthcare Content-Based Recommender System Using Natural Language Processing and Machine Learning Final Project Report Group 1 - DTI5125 uOttawa Data Science Applications Instructor Name: Prof. Arya Rahgozar

System Overview
The backend module, defined in crs_backend.py, serves as the computational engine for the Healthcare Literature Chatbot. It utilizes a content-based filtering approach to map user symptoms to biomedical literature by processing a curated dataset of research papers.

Technical Architecture
1. Data Processing and Asset Loading
The system initializes by loading serialized machine learning models and datasets from a designated export directory:

Dataframes: Loads paper metadata and display information.

Vectorizers: Utilizes pre-trained TF-IDF and entity vectorizers to transform text into numerical representations.

Knowledge Base: Integrates a JSON-based symptom rule set to facilitate clinical term matching.

2. Feature Engineering Strategy
The recommender employs a hybrid feature space:

TF-IDF Vectorization: Captures the semantic context of the user query.

Entity Extraction: Uses rule-based logic to identify specific biomedical terms from the query based on predefined symptom rules.

Feature Fusion: Combines these vectors into an enriched sparse matrix to improve retrieval precision.

3. Scoring and Recommendation Logic
Cosine Similarity: Calculates the base relevance between the query and the paper corpus in the enriched feature space.

Symptom Boosting: Applies a weighted boost to similarity scores when specific symptom matches are detected for a given disease category.

Domain Inference: Predicts the most likely disease domain by aggregating weighted votes from the top-k results and matched symptoms.