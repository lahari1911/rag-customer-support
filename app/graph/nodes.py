from typing import Any, Dict
from loguru import logger
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from app.core.config import get_settings
from app.core.retriever import Retriever
from app.graph.state import GraphState

settings = get_settings()

_retriever = Retriever()
_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=settings.llm_temperature,
    max_tokens=settings.llm_max_tokens,
    groq_api_key=settings.groq_api_key,
)


def intent_classifier_node(state: GraphState) -> Dict[str, Any]:
    query = state["user_query"]
    logger.info(f"[Node 1] Classifying: '{query[:50]}'")

    system_prompt = (
        "You are an intent classifier for customer support. "
        "Classify the query into EXACTLY one of these:\n"
        "- general_query: simple factual question\n"
        "- complex_query: refund, complaint, legal, account issue\n"
        "- out_of_scope: not related to our product\n\n"
        "Reply with ONLY the label. Nothing else."
    )

    try:
        response = _llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Query: {query}"),
        ])
        intent = response.content.strip().lower()

        valid = {"general_query", "complex_query", "out_of_scope"}
        if intent not in valid:
            intent = "general_query"

        logger.info(f"[Node 1] Intent = {intent}")
        return {"intent": intent}

    except Exception as e:
        logger.error(f"[Node 1] Error: {e}")
        return {"intent": "general_query", "error": str(e)}


def retrieval_node(state: GraphState) -> Dict[str, Any]:
    query = state["user_query"]
    logger.info(f"[Node 2] Searching ChromaDB...")

    try:
        result = _retriever.retrieve(query)
        return {
            "retrieved_context": result.context,
            "retrieval_scores": result.scores,
            "confidence_score": result.top_score,
            "source_pages": result.source_pages,
            "retrieval_successful": result.is_confident,
        }
    except Exception as e:
        logger.error(f"[Node 2] Error: {e}")
        return {
            "retrieved_context": "",
            "retrieval_scores": [],
            "confidence_score": 0.0,
            "source_pages": [],
            "retrieval_successful": False,
            "error": str(e),
        }


def escalation_check_node(state: GraphState) -> Dict[str, Any]:
    intent = state.get("intent", "general_query")
    confidence = state.get("confidence_score", 0.0)
    retrieval_ok = state.get("retrieval_successful", False)

    should_escalate = False
    reason = None

    if intent == "complex_query":
        should_escalate = True
        reason = "complex_query"
    elif intent == "out_of_scope":
        should_escalate = True
        reason = "out_of_scope"
    elif not retrieval_ok:
        should_escalate = True
        reason = "no_context"
    elif confidence < settings.confidence_threshold:
        should_escalate = True
        reason = "low_confidence"

    logger.info(f"[Node 3] escalate={should_escalate} | reason={reason}")
    return {
        "should_escalate": should_escalate,
        "escalation_reason": reason,
    }


def answer_generation_node(state: GraphState) -> Dict[str, Any]:
    query = state["user_query"]
    context = state.get("retrieved_context", "")
    sources = state.get("source_pages", [])

    logger.info(f"[Node 4] Generating answer...")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a helpful customer support assistant.
Answer using ONLY the context provided below.
If context is not enough say: I don't have enough information.
Never make up facts. Be polite and concise.

Context:
{context}

Sources: {sources}"""
        ),
        ("human", "{query}"),
    ])

    try:
        chain = prompt | _llm
        response = chain.invoke({
            "context": context or "No context found.",
            "sources": ", ".join(sources) if sources else "N/A",
            "query": query,
        })
        answer = response.content.strip()
        logger.info(f"[Node 4] Answer ready!")
        return {"raw_answer": answer}

    except Exception as e:
        logger.error(f"[Node 4] Error: {e}")
        return {
            "raw_answer": "Sorry, I am having trouble. Please try again.",
            "error": str(e),
        }


def hitl_node(state: GraphState) -> Dict[str, Any]:
    from app.hitl.escalation import HITLHandler

    query = state["user_query"]
    reason = state.get("escalation_reason", "unknown")

    logger.warning(f"[Node 5] Escalating! Reason: {reason}")

    handler = HITLHandler()
    human_response = handler.escalate(
        query=query,
        reason=reason,
        confidence=state.get("confidence_score", 0.0),
    )

    return {
        "escalated": True,
        "human_response": human_response,
    }


def output_node(state: GraphState) -> Dict[str, Any]:
    escalated = state.get("escalated", False)
    human_response = state.get("human_response")
    raw_answer = state.get("raw_answer", "")
    sources = state.get("source_pages", [])

    if escalated and human_response:
        final = f"{human_response}\n\n(Handled by human agent)"
    elif raw_answer:
        source_text = ""
        if sources:
            source_text = f"\n\nSources: {', '.join(sources)}"
        final = f"{raw_answer}{source_text}"
    else:
        final = (
            "Sorry, I could not find an answer. "
            "Please contact support@example.com"
        )

    logger.success(f"[Node 6] Final answer ready!")
    return {"final_answer": final}