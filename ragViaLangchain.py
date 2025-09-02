import os
from dotenv import load_dotenv

# LangChain + integrations
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# ---- Your small corpus ----
DOCS = [
    "Set up Next.js 14 with Tailwind and i18n (next-intl).",
    "Ubuntu server: pm2 for FastAPI on 127.0.0.1:8000 behind nginx.",
    "Vue 3 + Inertia form with bilingual labels and PDF export.",
    "Google Maps AdvancedMarkerElement for address pin and responsive embed.",
    "RAG: chunk docs, compute embeddings, retrieve top-k by cosine similarity.",
]

# ---- Embeddings + Vector store (Chroma) ----
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# in-memory; to persist, set persist_directory="chroma_db" and call .persist()
vectorstore = Chroma.from_texts(texts=DOCS, embedding=embeddings)

# ---- 1) Pure semantic search (no LLM): show top-k with scores ----


def semantic_search(query: str, k: int = 3):
    results = vectorstore.similarity_search_with_score(query, k=k)
    for doc, score in results:
        print(f"score={score:.4f}  |  {doc.page_content}")


# ---- 2) RAG: retriever -> prompt -> ChatOpenAI ----
retriever = vectorstore.as_retriever(
    search_type="similarity", search_kwargs={"k": 3})

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a concise assistant. Use ONLY the context to answer the question."),
        ("human",
         "Question: {question}\n\nContext:\n{context}\n\nAnswer briefly."),
    ]
)

llm = ChatOpenAI(model="gpt-5", temperature=0)
parser = StrOutputParser()

# Chain: retrieve docs -> format -> LLM -> text


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


rag_chain = (
    {
        "context": retriever | format_docs,   # docs -> concatenated text
        "question": RunnablePassthrough(),    # pass the user question through
    }
    | prompt
    | llm
    | parser
)

if __name__ == "__main__":
    q = "How do I pin an address on a map?"
    print("\n--- SEMANTIC SEARCH ---")
    semantic_search(q, k=3)

    print("\n--- RAG ANSWER ---")
    print(rag_chain.invoke(q))
