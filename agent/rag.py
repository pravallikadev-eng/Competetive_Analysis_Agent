import os
import pandas as pd
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Document
import google.generativeai as genai
from agent.utils import clean_text

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def build_index(csv_path: str):
    df = pd.read_csv(csv_path)
    documents = []

    for _, row in df.iterrows():
        content = f"""
        Competitor: {row['Competitor Name']}
        Product: {clean_text(row['Product Description'])}
        Marketing: {clean_text(row['Marketing Strategy'])}
        Finance: {clean_text(row['Financial Summary'])}
        """
        documents.append(Document(text=content))

    index = VectorStoreIndex.from_documents(documents)
    return index
