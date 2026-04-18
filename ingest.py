import os
from dotenv import load_dotenv
import pandas as pd
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

df = pd.read_csv("data/pet-health-symptoms-dataset.csv")

load_dotenv()

# Convert to documents
documents = []

for _, row in df.iterrows():
    row_text = " ".join([f"{col}: {row[col]}" for col in df.columns])
    
    documents.append(Document(page_content=row_text))

print(f"Loading... \n Converted to {len(documents)} documents")


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)

chunks = text_splitter.split_documents(documents)

print(f"Loading... \n Created {len(chunks)} Chunks")


embeddings = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(chunks,embeddings)

vectorstore.save_local("faiss_index")

print(f"Loading.... \n FAISS Created !")
