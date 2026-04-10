import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(BASE_DIR, "streamlit_export")

# -----------------------------------------------------------------------------
# LOAD ASSETS
# -----------------------------------------------------------------------------
papers = pd.read_csv(os.path.join(EXPORT_DIR, "papers.csv"))
papers_display = pd.read_csv(os.path.join(EXPORT_DIR, "papers_display.csv"))

X_enriched = sparse.load_npz(os.path.join(EXPORT_DIR, "X_enriched.npz"))

tfidf_vectorizer = joblib.load(os.path.join(EXPORT_DIR, "tfidf_vectorizer.joblib"))
entity_vectorizer = joblib.load(os.path.join(EXPORT_DIR, "entity_vectorizer.joblib"))

# classifier is optional in deployment
classifier_path = os.path.join(EXPORT_DIR, "classifier.joblib")
classifier = joblib.load(classifier_path) if os.path.exists(classifier_path) else None

with open(os.path.join(EXPORT_DIR, "symptom_rules.json"), "r") as f:
    SYMPTOM_RULES = json.load(f)

# -----------------------------------------------------------------------------
# LABEL MAP
# -----------------------------------------------------------------------------
LABEL_MAP = {
    "a": "Type 2 Diabetes",
    "b": "Hypothyroidism",
    "c": "Osteoporosis",
    "d": "Polycystic Ovary Syndrome (PCOS)",
    "e": "Cushing Disease",
    "f": "Metabolic Syndrome",
    "g": "Hashimoto's Thyroiditis",
    "h": "Adrenal Insufficiency",
    "i": "Chronic Kidney Disease",
    "j": "Obesity",
    "k": "Vitamin D Deficiency",
    "l": "Iron Deficiency Anemia",
    "m": "Lupus (SLE)",
    "n": "Rheumatoid Arthritis",
    "o": "Fibromyalgia"
}

# inverse map, useful if needed
DISEASE_TO_LABEL = {v.lower(): k for k, v in LABEL_MAP.items()}

# -----------------------------------------------------------------------------
# NORMALIZE PAPER DISEASE NAMES
# -----------------------------------------------------------------------------
papers["disease"] = papers["disease"].astype(str).fillna("").str.strip()
papers["disease_clean"] = papers["disease"].str.lower()

# -----------------------------------------------------------------------------
# TEXT CLEANING
# -----------------------------------------------------------------------------
def simple_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = "".join(ch if ch.isalpha() or ch.isspace() else " " for ch in text)
    text = " ".join(text.split())
    return text

# -----------------------------------------------------------------------------
# SAFE RULE NORMALIZATION
# Converts SYMPTOM_RULES keys to full disease names if they are label codes
# -----------------------------------------------------------------------------
def normalize_rule_key(raw_key: str) -> str:
    key = str(raw_key).strip()
    key_lower = key.lower()

    # if rule uses single-letter labels like "a", "b", etc.
    if key_lower in LABEL_MAP:
        return LABEL_MAP[key_lower]

    # if rule already uses disease names, keep as-is
    return key

# -----------------------------------------------------------------------------
# ENTITY EXTRACTION (rule-based lightweight extraction)
# -----------------------------------------------------------------------------
def extract_query_entities(query: str):
    query_clean = simple_clean(query)
    matched_terms = []

    for raw_key, terms in SYMPTOM_RULES.items():
        if not isinstance(terms, list):
            continue
        for term in terms:
            term_clean = simple_clean(str(term))
            if term_clean and term_clean in query_clean:
                matched_terms.append(term_clean)

    return sorted(list(set(matched_terms)))

# -----------------------------------------------------------------------------
# SYMPTOM SCORING
# -----------------------------------------------------------------------------
def get_symptom_scores(query: str):
    query_clean = simple_clean(query)
    disease_scores = {}

    for raw_key, terms in SYMPTOM_RULES.items():
        if not isinstance(terms, list):
            continue

        disease_name = normalize_rule_key(raw_key)
        score = 0
        matched = []

        for term in terms:
            term_clean = simple_clean(str(term))
            if term_clean and term_clean in query_clean:
                score += 1
                matched.append(term_clean)

        if score > 0:
            disease_scores[disease_name] = {
                "score": score,
                "matched_terms": sorted(list(set(matched)))
            }

    return disease_scores

# -----------------------------------------------------------------------------
# QUERY VECTOR
# -----------------------------------------------------------------------------
def build_query_vector(query: str):
    cleaned_query = simple_clean(query)

    query_tfidf = tfidf_vectorizer.transform([cleaned_query])

    matched_entities = extract_query_entities(query)
    entity_text = " ".join(matched_entities)
    query_entity = entity_vectorizer.transform([entity_text])

    query_enriched = sparse.hstack([query_tfidf, query_entity]).tocsr()

    return cleaned_query, matched_entities, query_enriched

# -----------------------------------------------------------------------------
# DOMAIN INFERENCE
# Uses boosted top results + symptom scores
# -----------------------------------------------------------------------------
def infer_domain_from_results(top_indices, top_scores, symptom_scores):
    weighted_votes = {}

    for idx, score in zip(top_indices, top_scores):
        disease = papers.iloc[idx]["disease"]
        weighted_votes[disease] = weighted_votes.get(disease, 0.0) + float(score)

    # give extra vote to symptom-matched diseases
    for disease, info in symptom_scores.items():
        weighted_votes[disease] = weighted_votes.get(disease, 0.0) + 0.50 * info["score"]

    if not weighted_votes:
        return "Unknown"

    return max(weighted_votes, key=weighted_votes.get)

# -----------------------------------------------------------------------------
# MAIN QUERY FUNCTION
# -----------------------------------------------------------------------------
def query_crs(user_query: str, top_k: int = 5, alpha: float = 0.50, debug: bool = False):
    cleaned_query, matched_entities, query_vector = build_query_vector(user_query)

    # base similarity
    sim_scores = cosine_similarity(query_vector, X_enriched).flatten()
    boosted_scores = sim_scores.copy()

    # symptom boosting
    symptom_scores = get_symptom_scores(user_query)

    if symptom_scores:
        paper_diseases = papers["disease_clean"]

        for disease_name, info in symptom_scores.items():
            disease_clean = str(disease_name).strip().lower()
            disease_mask = paper_diseases == disease_clean

            if disease_mask.any():
                boosted_scores[disease_mask.values] += alpha * info["score"]

    # rank results
    top_indices = np.argsort(boosted_scores)[::-1][:top_k]
    top_scores = boosted_scores[top_indices]

    predicted_domain = infer_domain_from_results(top_indices, top_scores, symptom_scores)

    # top result packaging
    top_results = []
    for idx, score in zip(top_indices, top_scores):
        row = papers.iloc[idx]

        explanation_parts = []

        if matched_entities:
            explanation_parts.append("Matched symptom and biomedical terms from the query.")

        if row.get("disease", "") == predicted_domain:
            explanation_parts.append("This paper belongs to the top inferred disease domain.")

        if "entity_explanation" in row and isinstance(row["entity_explanation"], str) and row["entity_explanation"].strip():
            explanation_parts.append("The paper also contains extracted biomedical entities supporting the match.")

        if not explanation_parts:
            explanation_parts.append("Retrieved based on semantic similarity in the enriched feature space.")

        top_results.append({
            "title": row.get("title", "Untitled"),
            "disease": row.get("disease", "Unknown"),
            "label": row.get("label", ""),
            "score": round(float(score), 4),
            "year": row.get("year", ""),
            "pmid": row.get("pmid", ""),
            "explanation": " ".join(explanation_parts)
        })

    matched_symptoms = []
    for disease, info in symptom_scores.items():
        matched_symptoms.extend(info["matched_terms"])
    matched_symptoms = sorted(list(set(matched_symptoms)))

    if debug:
        print("=== DEBUG ===")
        print("Cleaned query:", cleaned_query)
        print("Matched entities:", matched_entities)
        print("Symptom scores:", symptom_scores)
        print("Predicted domain:", predicted_domain)
        print("Top retrieved diseases:", [papers.iloc[idx]["disease"] for idx in top_indices])
        print("Top scores:", [float(x) for x in top_scores])
        print("==============")

    return {
        "cleaned_query": cleaned_query,
        "predicted_domain": predicted_domain,
        "matched_entities": matched_entities,
        "symptom_matches": matched_symptoms,
        "top_results": top_results
    }