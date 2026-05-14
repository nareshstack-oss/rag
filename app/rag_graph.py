"""
rag_graph.py  (speed-optimized version)
────────────────────────────────────────
Changes from original:
 - gpt-4o-mini for ALL nodes (was gpt-4o for generate)
 - Hallucination check REMOVED (saves 1 full LLM call)
 - TOP_K reduced to 3 (fewer chunks to grade)
 - Max 1 rewrite retry (was 2)
"""

import os
from typing import List, Literal
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from app.ingestion import get_vectorstore

load_dotenv()

TOP_K = int(os.getenv("TOP_K_RETRIEVAL", 3))

# ── Single fast LLM for everything ────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ══════════════════════════════════════════════════════════════════
# STATE
# ══════════════════════════════════════════════════════════════════
class GraphState(BaseModel):
    question:    str
    documents:   List[Document] = []
    generation:  str            = ""
    retry_count: int            = 0


# ══════════════════════════════════════════════════════════════════
# GRADING SCHEMA
# ══════════════════════════════════════════════════════════════════
class GradeRelevance(BaseModel):
    score: Literal["yes", "no"] = Field(
        description="'yes' if document is relevant to the question."
    )


# ══════════════════════════════════════════════════════════════════
# NODES
# ══════════════════════════════════════════════════════════════════

def retrieve(state: GraphState) -> dict:
    print(f"\n🔍 Retrieving top {TOP_K} chunks...")
    vectorstore = get_vectorstore()
    retriever   = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    docs        = retriever.invoke(state.question)
    print(f"   → {len(docs)} chunks retrieved")
    return {"documents": docs}


def grade_documents(state: GraphState) -> dict:
    print("\n📊 Grading relevance...")
    grader = llm.with_structured_output(GradeRelevance)
    system = "You are a grader. Answer 'yes' if the document is relevant to the question, 'no' otherwise."
    relevant = []
    for i, doc in enumerate(state.documents):
        result = grader.invoke([
            SystemMessage(content=system),
            HumanMessage(content=f"Question: {state.question}\n\nDocument:\n{doc.page_content[:500]}")
        ])
        if result.score == "yes":
            relevant.append(doc)
            print(f"   ✓ Chunk {i+1}: relevant")
        else:
            print(f"   ✗ Chunk {i+1}: skipped")
    return {"documents": relevant}


def rewrite_query(state: GraphState) -> dict:
    print("\n✏️  Rewriting query...")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Rephrase the question to improve document retrieval. Return ONLY the rephrased question."),
        ("human", "Question: {question}")
    ])
    new_q = (prompt | llm | StrOutputParser()).invoke({"question": state.question})
    print(f"   → {new_q}")
    return {"question": new_q, "retry_count": state.retry_count + 1}


def generate(state: GraphState) -> dict:
    print("\n💬 Generating answer...")
    context = "\n\n---\n\n".join(
        f"[{doc.metadata.get('source_file','?')} p.{doc.metadata.get('page','?')}]\n{doc.page_content}"
        for doc in state.documents
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer the question using ONLY the provided document context. "
         "Cite source file and page. If the answer isn't in the context, say so clearly."),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")
    ])
    answer = (prompt | llm | StrOutputParser()).invoke({
        "context":  context,
        "question": state.question
    })
    print(f"   → {len(answer)} chars generated")
    return {"generation": answer}


# ══════════════════════════════════════════════════════════════════
# CONDITIONAL EDGES
# ══════════════════════════════════════════════════════════════════

def route_after_grading(state: GraphState) -> Literal["generate", "rewrite_query"]:
    if state.documents:
        return "generate"
    if state.retry_count < 1:      # max 1 retry (was 2)
        return "rewrite_query"
    print("   ⚠️  No relevant docs found — generating best-effort answer")
    return "generate"


# ══════════════════════════════════════════════════════════════════
# BUILD GRAPH
# ══════════════════════════════════════════════════════════════════

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("retrieve",        retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_query",   rewrite_query)
    graph.add_node("generate",        generate)

    graph.add_edge(START,             "retrieve")
    graph.add_edge("retrieve",        "grade_documents")

    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query"}
    )

    graph.add_edge("rewrite_query",   "retrieve")
    graph.add_edge("generate",        END)      # direct to END — no hallucination check

    return graph.compile()


rag_graph = build_graph()


def run_query(question: str) -> dict:
    print(f"\n{'='*50}\nQuestion: {question}\n{'='*50}")
    final = rag_graph.invoke(GraphState(question=question))
    return {
        "question":    final["question"],
        "answer":      final["generation"],
        "sources":     [
            {
                "file":    d.metadata.get("source_file", "unknown"),
                "page":    d.metadata.get("page", "?"),
                "snippet": d.page_content[:200] + "..."
            }
            for d in final["documents"]
        ],
        "retry_count": final.get("retry_count", 0),
    }