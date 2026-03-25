from typing import Dict

# High-level intent -> template response
INTENT_RESPONSES: Dict[str, str] = {
    "order_status": (
        "To help with your order status, please share your order ID. "
        "You can also track it from the Orders section in your account."
    ),
    "refund": (
        "Refunds are usually processed within 5–7 business days once approved. "
        "Please provide your order ID and a brief reason so we can start the refund process."
    ),
    "billing": (
        "For billing issues, please verify the last 4 digits of your payment method and "
        "share the transaction date. Our team will review any incorrect charges."
    ),
    "technical_issue": (
        "Sorry for the inconvenience. Please try clearing cache, updating the app, or "
        "using a different browser. If the issue persists, share a screenshot and device details."
    ),
}

FALLBACK_RESPONSE = (
    "Sorry, this query is not fully clear. Could you rephrase it or provide more details "
    "about your issue (billing, refund, order status, or technical problem)?"
)

def get_response_for_intent(intent: str, confidence: float, threshold: float = 0.5) -> str:
    """
    Map predicted intent + confidence to a user-facing response template.
    If confidence is low or intent unknown, return fallback.
    """
    if confidence < threshold or intent not in INTENT_RESPONSES:
        return FALLBACK_RESPONSE
    return INTENT_RESPONSES[intent]
