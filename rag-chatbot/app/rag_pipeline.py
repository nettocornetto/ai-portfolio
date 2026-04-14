"""
RAG pipeline — the heart of the chatbot.

How it works
────────────
1. User question → Retriever fetches the top-K most similar chunks from ChromaDB
2. Retrieved chunks + question → stuffed into a prompt
3. LLM generates a grounded answer
4. Source documents are returned alongside the answer for transparency

LangChain Expression Language (LCEL) makes the chain composable:
  retriever | format_docs | prompt | llm | output_parser
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI

from .config import settings
from .vector_store import get_retriever

SYSTEM_PROMPT = """You are a helpful support assistant. Answer the user's question
using ONLY the context provided below. If the answer is not contained in the context,
say "I don't have enough information to answer that" — do NOT make anything up.

Context:
{context}
"""


def _format_docs(docs) -> str:
    """Concatenate retrieved chunks into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    """Return a fully wired RAG chain using LCEL."""
    retriever = get_retriever()

    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        openai_api_key=settings.openai_api_key,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    # Retrieve docs AND pass the question through simultaneously
    retrieve_and_pass = RunnableParallel(
        context=retriever | _format_docs,
        question=RunnablePassthrough(),
        source_documents=retriever,
    )

    chain = retrieve_and_pass | {
        "answer": (
            {"context": lambda x: x["context"], "question": lambda x: x["question"]}
            | prompt
            | llm
            | StrOutputParser()
        ),
        "source_documents": lambda x: [
            {"content": d.page_content, "metadata": d.metadata}
            for d in x["source_documents"]
        ],
    }

    return chain


# Singleton — built once on startup, reused across requests
_chain = None


def get_chain():
    global _chain
    if _chain is None:
        _chain = build_rag_chain()
    return _chain


def query(question: str) -> dict:
    """Run the RAG chain and return answer + source chunks."""
    return get_chain().invoke(question)
