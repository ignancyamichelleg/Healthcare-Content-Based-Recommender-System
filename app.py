import streamlit as st
from crs_backend import query_crs

# -----------------------------------------------------------------------------
# HELPER
# -----------------------------------------------------------------------------
def build_personalized_query(age, sex, symptoms, concerns):
    parts = []

    if age:
        parts.append(f"Age: {age}")
    if sex and sex != "Prefer not to say":
        parts.append(f"Sex/Gender: {sex}")
    if symptoms:
        parts.append(f"Symptoms: {symptoms}")
    if concerns:
        parts.append(f"Additional concerns: {concerns}")

    return " | ".join(parts)

# -----------------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Healthcare Literature Chatbot",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------------
st.title("🩺 Healthcare Literature Chatbot")
st.write(
    "This interactive app explores biomedical literature based on user-reported symptoms. "
    "It predicts a likely disease domain and retrieves the most relevant research papers."
)

st.warning(
    "This application is for academic and biomedical literature retrieval purposes only. "
    "It does not provide a medical diagnosis."
)

# -----------------------------------------------------------------------------
# FORM
# -----------------------------------------------------------------------------
with st.form("user_form"):
    st.subheader("User Information")

    name = st.text_input("Name")
    age = st.number_input("Age", min_value=0, max_value=120, step=1)
    sex = st.selectbox("Sex / Gender", ["Prefer not to say", "Female", "Male", "Other"])

    symptoms = st.text_area(
        "Describe your symptoms",
        placeholder="Example: fatigue, weight gain, cold intolerance"
    )

    concerns = st.text_area(
        "Additional concerns or background",
        placeholder="Example: family history of thyroid disease, recent changes in appetite"
    )

    submitted = st.form_submit_button("Analyze")

# -----------------------------------------------------------------------------
# RESULTS
# -----------------------------------------------------------------------------
if submitted:
    if not symptoms.strip():
        st.error("Please enter at least one symptom.")
    else:
        full_query = build_personalized_query(age, sex, symptoms, concerns)

        with st.spinner("Analyzing symptoms and retrieving relevant literature..."):
            result = query_crs(full_query, top_k=5)

        if name.strip():
            st.markdown(f"## Hello, {name} 👋")
        else:
            st.markdown("## Hello 👋")

        st.markdown("### Likely Disease Domain")
        st.info(result["predicted_domain"])

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Matched Query Entities")
            if result["matched_entities"]:
                st.write(", ".join(result["matched_entities"]))
            else:
                st.write("No specific biomedical entities detected.")

        with col2:
            st.markdown("### Symptom-Based Matches")
            if result["symptom_matches"]:
                st.write(", ".join(result["symptom_matches"]))
            else:
                st.write("No symptom rules matched directly.")

        st.markdown("### Retrieved Papers")

        for i, paper in enumerate(result["top_results"], start=1):
            with st.expander(f"{i}. {paper['title']}"):
                st.write(f"**Disease Category:** {paper['disease']}")
                st.write(f"**Similarity Score:** {paper['score']}")
                if paper["year"] != "":
                    st.write(f"**Year:** {paper['year']}")
                if paper["pmid"] != "":
                    st.write(f"**PMID:** {paper['pmid']}")
                st.write(f"**Why this was retrieved:** {paper['explanation']}")

        st.markdown("---")
        st.caption(
            "The result reflects a likely disease domain based on symptom similarity and literature retrieval. "
            "It is not a confirmed diagnosis."
        )