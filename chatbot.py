import sys
try:
    import cgi
except ImportError:
    import legacy_cgi as cgi
    sys.modules['cgi'] = cgi
    
import streamlit as st
import json
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 2. Setup & NLP Data
# Download necessary NLTK data for tokenization 
nltk.download('punkt')

# Load the FAQ dataset 
with open('faqs.json', 'r') as f:
    faq_data = json.load(f)

questions = [item['question'] for item in faq_data]
answers = [item['answer'] for item in faq_data]

# 3. Vectorization (TF-IDF)
# Converts text to numerical vectors to measure similarity 
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

def get_bot_response(user_input):
    # Process user question
    user_vec = vectorizer.transform([user_input])
    
    # Calculate similarity between user input and all FAQ questions 
    similarities = cosine_similarity(user_vec, question_vectors)
    
    # Find the index of the most similar question
    best_match_idx = similarities.argmax()
    
    # Only return an answer if the similarity is above a certain threshold (0.2)
    if similarities[0][best_match_idx] > 0.2:
        return answers[best_match_idx]
    else:
        return "I'm sorry, I couldn't find an exact match for that question. Please try rephrasing or contact support."

# 4. Streamlit UI 
st.set_page_config(page_title="AI FAQ Chatbot", page_icon="🤖")

st.title("🤖 AI FAQ Chatbot")
st.markdown("""
    This bot matches your questions to our FAQ database using **NLP and Cosine Similarity**. 
    Ask me about AI or the CodeAlpha Internship!
""")

# Chat Interface
user_query = st.text_input("You:", placeholder="e.g., How do I submit tasks?")

if st.button("Ask Bot"):
    if user_query.strip():
        with st.spinner("Thinking..."):
            response = get_bot_response(user_query)
            st.info(f"**Bot:** {response}") 
    else:
        st.warning("Please enter a question first.")

# Footer for Internship
st.divider()
st.caption("CodeAlpha Artificial Intelligence Internship | Task 2")