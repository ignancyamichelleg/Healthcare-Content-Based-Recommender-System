Healthcare Content-Based Recommender System Using Natural Language Processing and Machine Learning Final Project Report Group 1 - DTI5125 uOttawa Data Science Applications Instructor Name: Prof. Arya Rahgozar

Application Overview
The frontend module, defined in app.py, provides an interactive Streamlit interface for users to engage with the healthcare literature retrieval system. It is designed to collect user health data and present research findings in an accessible format.

Core Functionalities
1. User Input Interface
The application features a structured form to gather comprehensive query data:

Demographics: Inputs for name, age, and sex/gender.

Qualitative Data: Text areas for describing primary symptoms and additional medical concerns.

Query Construction: A helper function aggregates these inputs into a formatted string for backend processing.

2. Analysis and Visualization
Upon submission, the interface provides several layers of feedback:

Disease Domain Prediction: Highlights the inferred disease category identified by the backend.

Match Transparency: Lists specific biomedical entities and symptoms detected within the user's query.

Result Display: Presents the top five relevant papers within expandable sections, including the title, disease category, similarity score, and a brief explanation for the retrieval.

Usage and Safety
Environment: The application requires a Python environment with Streamlit and the associated backend dependencies.

Disclaimer: A prominent warning is included to clarify that the tool is for academic and literature retrieval purposes only and does not provide medical diagnoses.