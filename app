# app.py

import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from transformers import pipeline
from pdf2image import convert_from_bytes
import pytesseract

# --- Configuration ---
POPPLER_PATH = r"C:\poppler\Library\bin"  # Change to your Poppler bin folder

# Function to split text into chunks
def split_text(text):
    if not text.strip():
        return []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    return text_splitter.split_text(text)

# Function to create FAISS vector store
def get_vector_store(text_chunks):
    if not text_chunks:
        st.error("No text found to create embeddings.")
        return None
    embeddings_model = HuggingFaceEmbeddings()
    try:
        vector_store = FAISS.from_texts(text_chunks, embedding=embeddings_model)
        return vector_store
    except Exception as e:
        st.error(f"Error creating vector store: {e}")
        return None

# OCR function for scanned PDFs
def ocr_pdf(pdf_file):
    images = convert_from_bytes(pdf_file.read(), poppler_path=POPPLER_PATH)
    text = ""
    for img in images:
        text += pytesseract.image_to_string(img)
    return text

# Optional: verify Poppler installation
def verify_poppler(pdf_path):
    try:
        with open(pdf_path, "rb") as f:
            images = convert_from_bytes(f.read(), poppler_path=POPPLER_PATH)
        print(f"Number of pages: {len(images)}")
    except Exception as e:
        print(f"Poppler error: {e}")

# Main Streamlit app
def main():
    st.title(" GDL PDF Chatbot")

    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None:
        try:
            # Try PyPDF2 first
            pdf_reader = PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
            
            # If no text, use OCR
            if not text.strip():
                st.info("No text found, performing OCR...")
                uploaded_file.seek(0)  # Reset file pointer
                text = ocr_pdf(uploaded_file)
            
            if not text.strip():
                st.warning("The PDF has no extractable text even after OCR.")
                return

            st.success("PDF loaded successfully!")
            st.subheader("Preview of PDF text")
            st.write(text[:500])  # Preview first 500 characters

            # Split text and create vector store
            text_chunks = split_text(text)
            vector_store = get_vector_store(text_chunks)
            if vector_store is None:
                return

            # Ask user questions
            st.subheader("Ask a question about the PDF")
            user_question = st.text_input("Type your question here:")

            if user_question:
                # Retrieve relevant chunks
                docs = vector_store.similarity_search(user_question, k=3)
                if not docs:
                    st.write("No relevant content found in PDF.")
                    return
                
                # Create HuggingFace LLM pipeline
                hf_pipeline = pipeline(
                    "text2text-generation",
                    model="google/flan-t5-small",
                    tokenizer="google/flan-t5-small",
                    max_length=512
                )
                llm = HuggingFacePipeline(pipeline=hf_pipeline)

                # Create QA chain
                prompt_template = """Use the following context to answer the question.
Context: {context}
Question: {question}
Answer:"""
                PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
                chain = load_qa_chain(llm, chain_type="stuff", prompt=PROMPT)
                answer = chain.run(input_documents=docs, question=user_question)
                st.subheader("Answer")
                st.write(answer)

        except Exception as e:
            st.error(f"Error reading PDF: {e}")
    else:
        st.info("Please upload a PDF file to start.")

if __name__ == "__main__":
    main()
