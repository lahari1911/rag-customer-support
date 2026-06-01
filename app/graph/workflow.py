from langgraph.graph import StateGraph, END
from loguru import logger
from app.graph.state import GraphState
from app.graph.nodes import (
    intent_classifier_node,
    retrieval_node,
    escalation_check_node,
    answer_generation_node,
    hitl_node,
    output_node,
)


# ── ROUTING FUNCTION ──────────────────────────────────────
def route_after_check(state: GraphState) -> str:
    """
    This function decides which node comes after escalation_check.

    should_escalate = True  → go to hitl node
    should_escalate = False → go to answer_generation node
    """
    if state.get("should_escalate"):
        reason = state.get("escalation_reason")
        logger.info(f"[Router] Going to HITL → reason: {reason}")
        return "hitl"
    else:
        logger.info("[Router] Going to Answer Generation")
        return "answer_generation"


# ── BUILD WORKFLOW ────────────────────────────────────────
def build_workflow():
    """
    Connects all nodes into one complete pipeline.

    Flow:
    intent_classifier
         ↓
      retrieval
         ↓
    escalation_check
         ↓          ↓
        hitl    answer_generation
         ↓          ↓
           output (END)
    """

    # Step 1: Create graph
    graph = StateGraph(GraphState)

    # Step 2: Add all nodes
    graph.add_node("intent_classifier", intent_classifier_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("escalation_check", escalation_check_node)
    graph.add_node("answer_generation", answer_generation_node)
    graph.add_node("hitl", hitl_node)
    graph.add_node("output", output_node)

    # Step 3: Set starting node
    graph.set_entry_point("intent_classifier")

    # Step 4: Connect nodes with arrows
    graph.add_edge("intent_classifier", "retrieval")
    graph.add_edge("retrieval", "escalation_check")

    # Step 5: Conditional arrow from escalation_check
    # goes to hitl OR answer_generation based on route_after_check
    graph.add_conditional_edges(
        "escalation_check",
        route_after_check,
        {
            "hitl": "hitl",
            "answer_generation": "answer_generation",
        },
    )

    # Step 6: Both paths end at output
    graph.add_edge("hitl", "output")
    graph.add_edge("answer_generation", "output")
    graph.add_edge("output", END)

    # Step 7: Compile and return
    compiled = graph.compile()
    logger.info("Workflow compiled successfully!")
    return compiled


# ── RUN QUERY ─────────────────────────────────────────────
workflow = build_workflow()


def run_query(query: str) -> dict:
    """
    This is what the API calls.
    Send a question → get full state back with answer.
    """
    logger.info(f"New query: '{query[:60]}'")

    # Start with empty state, only user_query filled
    initial_state: GraphState = {
        "user_query": query,
        "intent": None,
        "retrieved_context": None,
        "retrieval_scores": None,
        "confidence_score": None,
        "source_pages": None,
        "retrieval_successful": None,
        "raw_answer": None,
        "should_escalate": None,
        "escalation_reason": None,
        "escalated": None,
        "human_response": None,
        "final_answer": None,
        "error": None,
    }

    # Run through all nodes
    final_state = workflow.invoke(initial_state)

    return final_state