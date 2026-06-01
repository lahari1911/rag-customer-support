import json
import datetime
import hashlib
import time
from loguru import logger
from app.core.config import get_settings

settings = get_settings()


class HITLHandler:

    # Messages shown based on escalation reason
    REASONS = {
        "low_confidence": "AI found related content but is not confident enough.",
        "no_context":     "No relevant content found in knowledge base.",
        "complex_query":  "Query needs human judgment (refund/legal/account).",
        "out_of_scope":   "Query is not related to our product.",
    }

    def escalate(
        self,
        query: str,
        reason: str,
        confidence: float = 0.0,
        context: str = "",
    ) -> str:
        """
        Main method — decides mock or webhook based on .env setting.
        """
        mode = settings.hitl_mode.lower()

        if mode == "mock":
            return self._mock_escalation(query, reason, confidence)
        elif mode == "webhook":
            return self._webhook_escalation(query, reason, confidence, context)
        else:
            logger.warning(f"Unknown HITL_MODE: {mode}. Using mock.")
            return self._mock_escalation(query, reason, confidence)

    def _mock_escalation(
        self, query: str, reason: str, confidence: float
    ) -> str:
        """
        Development mode.
        Prints ticket details in terminal.
        Waits for human to type a response.
        If running via API, returns automatic response.
        """
        ticket = self._create_ticket(query, reason, confidence)
        msg = self.REASONS.get(reason, "Escalated.")

        # Print ticket details in terminal
        logger.warning("=" * 50)
        logger.warning("  HUMAN ESCALATION TRIGGERED")
        logger.warning("=" * 50)
        logger.warning(f"  Ticket   : {ticket['ticket_id']}")
        logger.warning(f"  Reason   : {msg}")
        logger.warning(f"  Query    : {query}")
        logger.warning(f"  Confidence: {confidence:.2f}")
        logger.warning("=" * 50)

        # Try to get human input if running in terminal
        try:
            import sys
            if sys.stdin.isatty():
                human_input = input(
                    "\n[HUMAN AGENT] Type your response "
                    "(or press Enter for automatic): "
                ).strip()
                if human_input:
                    return human_input
        except Exception:
            pass

        # Automatic response for API mode
        return (
            f"Thank you for reaching out! Your query has been "
            f"escalated to our support team. "
            f"Ticket ID: {ticket['ticket_id']}. "
            f"A specialist will respond within 24 hours."
        )

    def _webhook_escalation(
        self, query: str, reason: str, confidence: float, context: str
    ) -> str:
        """
        Production mode.
        Sends ticket to external support system via HTTP POST.
        """
        import urllib.request

        ticket = self._create_ticket(query, reason, confidence)
        ticket["context_preview"] = context[:300]

        payload = json.dumps(ticket).encode("utf-8")

        try:
            req = urllib.request.Request(
                url=settings.hitl_webhook_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if "response" in data:
                    return data["response"]

        except Exception as e:
            logger.error(f"Webhook failed: {e}")

        return (
            f"Your query has been escalated. "
            f"Ticket ID: {ticket['ticket_id']}. "
            f"We will respond within 24 hours."
        )

    def _create_ticket(
        self, query: str, reason: str, confidence: float
    ) -> dict:
        """Creates a unique ticket for every escalation."""
        ticket_id = "TKT-" + hashlib.md5(
            f"{query}{time.time()}".encode()
        ).hexdigest()[:8].upper()

        return {
            "ticket_id": ticket_id,
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "reason": reason,
            "query": query,
            "confidence_score": confidence,
            "priority": "high" if reason == "complex_query" else "medium",
        }