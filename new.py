import ollama
import streamlit as st
import numpy as np

st.title("My First Ragbot")

# Read text file
with open("data.txt", "r") as file:
    text = file.read()

# Split text into chunks
chunks = text.split("\n\n")

# Create embeddings for each chunk
chunk_vectors = []

for chunk in chunks:
    response = ollama.embed(
        model="nomic-embed-text",
        input=chunk
    )

    vector = response["embeddings"][0]
    chunk_vectors.append(vector)

# Ask question
question = st.chat_input("Ask Something...")

if question:

    with st.chat_message("user"):
        st.write(question)

    # Create embedding for question
    response = ollama.embed(
        model="nomic-embed-text",
        input=question
    )

    question_vector = response["embeddings"][0]

    # Calculate similarity
    score = []

    for vector in chunk_vectors:
        similarity = np.dot(question_vector, vector) / (
            np.linalg.norm(question_vector) *
            np.linalg.norm(vector)
        )

        score.append(similarity)

    # Find best chunk
    best_index = np.argmax(score)
    best_chunk = chunks[best_index]

    # Create prompt
    prompt = f"""
Context:
{best_chunk}

Question:
{question}

Answer the question using the context above.
"""

    # Ask Ollama
    response = ollama.chat(
        model="gemma",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"]

    # Display answer
    with st.chat_message("assistant"):
        st.write(answer)