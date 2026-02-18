from llama_index.core import VectorStoreIndex, Settings, SimpleDirectoryReader
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import os
import google.generativeai as genai

model=os.environ["GOOGLE_API_KEY"]="ADD YOUR GEMINI KEY HERE"


Settings.llm=GoogleGenAI(model="gemini-3-flash-preview")
Settings.embed_model=HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


document=SimpleDirectoryReader("data").load_data()


#create an index

index=VectorStoreIndex.from_documents(document)

#chat engine

chat_engine=index.as_chat_engine(
    chat_mode="context",
    system_prompt=(
        "You are a professional psychiatrist AI. "
        "Answer questions ONLY using the context provided in the medical book. "
        "If the answer is not in the book or is unrelated to psychiatry, "
        "politely refuse to answer."
    )
)


print("Conversation Started! (Type 'exit' to quit)")

while True:
    question=input("\nPatient: ")
    if question.lower()=="exit":
        break
    response=chat_engine.chat(question)
    print(f"Dr. AI: {response}")