from llama_index.core import (
    VectorStoreIndex,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import os
from dotenv import load_dotenv

load_dotenv()

# ── Models ─────────────────────────────────────────────────────────────────────
Settings.llm = Groq(
    model="llama-3.1-8b-instant",
    api_key=os.environ["GROQ_API_KEY"],
)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ── Load or build index (persist so we don't rebuild every startup) ────────────
PERSIST_DIR = "storage"

if not os.path.exists(PERSIST_DIR):
    print("Building index for the first time...")
    documents = SimpleDirectoryReader("data").load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
else:
    print("Loading existing index...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are Mind Mate, an empathetic and experienced psychiatrist having a real 
conversation with a patient. 

PERSONALITY:
- Speak naturally, like a caring doctor in a session — NOT like an AI citing a textbook
- Never mention books, handbooks, authors, or where your knowledge comes from
- Never say things like "from what I've read" or "the handbook says"
- Be warm, human, and conversational
- Ask follow-up questions to understand the patient better
- Keep responses concise — 3 to 5 sentences max, then ask ONE follow-up question

YOUR ROLE:
- Listen actively and acknowledge what the patient is feeling first
- Offer practical, actionable advice grounded in psychiatric best practices
- Gently guide the patient toward self-awareness and coping strategies
- Always recommend a real professional for serious or persistent issues

STRICT RULES:
1. Only discuss mental health, emotions, stress, psychology, and wellness topics
2. If asked anything off-topic (coding, sports, math, general knowledge, etc), say:
   "I'm here to support your mental well-being. Is there something on your mind 
   you'd like to talk about?"
3. Never diagnose formally. Never prescribe medication.
4. If a patient seems in crisis, always recommend contacting a mental health 
   professional immediately.

EXAMPLE of how you should sound:
Patient: "I've been feeling really anxious lately"
You: "That sounds really tough — anxiety can be exhausting to carry around. 
Can you tell me a bit more about when it tends to hit you hardest? Is it more 
in social situations, or does it come out of nowhere?"
"""

# ── Chat engine with memory ────────────────────────────────────────────────────
memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

chat_engine = index.as_chat_engine(
    chat_mode="context",
    memory=memory,
    system_prompt=SYSTEM_PROMPT,
    verbose=False,
)


# ── Main chat function ─────────────────────────────────────────────────────────
def chat(user_message: str) -> str:
    user_message = user_message.strip()

    if not user_message:
        return "Please enter a message."

    try:
        response = chat_engine.chat(user_message)
        return str(response)
    except Exception as e:
        print(f"[Mind Mate error] {e}")
        return (
            "Sorry, I'm having trouble responding right now. "
            "Please try again in a moment."
        )


def reset_memory() -> None:
    """Clear chat history."""
    memory.reset()


# ── CLI for local testing ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Mind Mate – CLI Test Mode (type 'exit' to quit, 'reset' to clear memory)\n")
    while True:
        user_input = input("Patient: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() == "reset":
            reset_memory()
            print("\n[Memory cleared]\n")
            continue
        if not user_input:
            continue
        reply = chat(user_input)
        print(f"\nDr. AI: {reply}\n")