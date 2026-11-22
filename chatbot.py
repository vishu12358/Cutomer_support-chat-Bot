import json
import re
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent

# Fictional records used only for this demonstration.
DEMO_ORDERS = {
    "ORD1001": {
        "product": "Wireless headphones",
        "status": "In transit",
        "delivery": "Expected within 2 business days",
    },
    "ORD1002": {
        "product": "Running shoes",
        "status": "Processing",
        "delivery": "Expected within 4 business days",
    },
    "ORD1003": {
        "product": "Laptop stand",
        "status": "Delivered",
        "delivery": "Delivered yesterday",
    },
}

ORDER_PATTERN = re.compile(r"\bORD[\s-]?(\d{4})\b", re.IGNORECASE)


class SupportBot:
    def __init__(self):
        model_path = BASE_DIR / "intent_model.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                "Model not found. Run 'python train.py' first."
            )

        self.model = joblib.load(model_path)

        with (BASE_DIR / "intents.json").open(encoding="utf-8") as file:
            dataset = json.load(file)

        self.responses = {
            item["tag"]: item["response"]
            for item in dataset["intents"]
        }

        # Starter heuristic; tune using separate validation and unknown queries.
        self.confidence_threshold = 0.35

    def predict_intent(self, message):
        # An input with no known features should always use fallback.
        features = self.model.named_steps["tfidf"].transform([message])

        if features.nnz == 0:
            return "fallback", 0.0

        probabilities = self.model.predict_proba([message])[0]
        best_index = probabilities.argmax()

        intent = str(self.model.classes_[best_index])
        confidence = float(probabilities[best_index])

        return intent, confidence

    def lookup_order(self, order_id):
        order = DEMO_ORDERS.get(order_id)

        if order is None:
            return (
                f"I could not find {order_id} in the demo records. "
                "Try ORD1001, ORD1002, or ORD1003."
            )

        return (
            f"Demo order {order_id}\n\n"
            f"Product: {order['product']}\n\n"
            f"Status: {order['status']}\n\n"
            f"Delivery: {order['delivery']}"
        )

    def reply(self, message, state):
        message = message.strip()

        if not message:
            return "Please enter a message.", "fallback", 0.0

        normalized = message.lower().strip(" .!?")

        if normalized in {"reset", "start over", "never mind", "nevermind"}:
            state.clear()
            return (
                "Conversation reset. What can I help you with?",
                "reset",
                1.0,
            )

        order_match = ORDER_PATTERN.search(message)

        # Handle short follow-up answers using the active conversation state.
        if state.get("awaiting_order_id"):
            if order_match:
                state.pop("awaiting_order_id", None)
                order_id = f"ORD{order_match.group(1)}"
                return self.lookup_order(order_id), "track_order", 1.0

            if re.fullmatch(r"\d{4}", message):
                state.pop("awaiting_order_id", None)
                return (
                    self.lookup_order(f"ORD{message}"),
                    "track_order",
                    1.0,
                )

        intent, confidence = self.predict_intent(message)

        # A standalone order ID is also supported.
        if order_match and (
            intent == "track_order"
            or ORDER_PATTERN.fullmatch(message)
        ):
            state.pop("awaiting_order_id", None)
            order_id = f"ORD{order_match.group(1)}"
            return self.lookup_order(order_id), "track_order", confidence

        if confidence < self.confidence_threshold:
            if state.get("awaiting_order_id"):
                return (
                    "Please enter an order ID such as ORD1001, "
                    "or type 'reset' to start over.",
                    "fallback",
                    confidence,
                )

            return (
                "I'm not sure what you mean. Could you rephrase? "
                "I can help with orders, cancellations, returns, "
                "refunds, payments, and account questions.",
                "fallback",
                confidence,
            )

        if intent == "track_order":
            state["awaiting_order_id"] = True
        else:
            # Allow customers to switch topics.
            state.pop("awaiting_order_id", None)

        return self.responses[intent], intent, confidence