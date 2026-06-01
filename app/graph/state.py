from typing import TypedDict, List, Optional


class GraphState(TypedDict):
    """
    This is the TRAY that carries data through every step.

    Flow:
    user_query → intent → retrieved_context → raw_answer → final_answer
    """

    # What user asked
    user_query: str

    # What type of question it is
    # "general_query" or "complex_query" or "out_of_scope"
    intent: Optional[str]

    # What we found in ChromaDB
    retrieved_context: Optional[str]
    retrieval_scores: Optional[List[float]]
    confidence_score: Optional[float]
    source_pages: Optional[List[str]]
    retrieval_successful: Optional[bool]

    # Answer from LLM
    raw_answer: Optional[str]

    # Escalation decision
    should_escalate: Optional[bool]
    escalation_reason: Optional[str]
    escalated: Optional[bool]
    human_response: Optional[str]

    # Final answer shown to user
    final_answer: Optional[str]

    # If anything goes wrong
    error: Optional[str]