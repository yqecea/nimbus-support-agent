"""LangChain tools bound to the retriever and the SQLite account store."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from langgraph.types import interrupt

from .db import lookup_account as db_lookup_account
from .db import record_refund, refund_eligibility
from .retrieval import ImprovedRetriever, format_passages


def make_tools(retriever: ImprovedRetriever, db_path: Path, as_of: date) -> list[BaseTool]:
    @tool
    def search_docs(query: str) -> str:
        """Search the Nimbus documentation. Returns the most relevant passages with doc ids and
        section names. Always use this before answering product or policy questions."""
        hits = retriever.search(query)
        return format_passages(hits)

    @tool
    def lookup_account(account_id: str) -> str:
        """Look up a Nimbus account by its ID (for example ACC-1042). Returns plan, seats, storage
        usage and limit in GB, renewal date, payment method, last payment, and refunds issued."""
        account = db_lookup_account(db_path, account_id)
        if not account:
            return json.dumps({"error": f"Account {account_id} was not found."})
        return json.dumps(account, ensure_ascii=False)

    @tool
    def request_refund(account_id: str, reason: str) -> str:
        """Start a refund for an account's most recent charge. Eligibility is checked in code
        against the 14-day refund policy. Eligible requests pause for human approval before any
        refund is recorded."""
        account = db_lookup_account(db_path, account_id)
        if not account:
            return json.dumps({"error": f"Account {account_id} was not found."})
        eligibility = refund_eligibility(account, as_of)
        if not eligibility["eligible"]:
            return json.dumps(
                {
                    "account_id": account["account_id"],
                    "eligible": False,
                    "reason": eligibility["reason"],
                    "refund_issued": False,
                }
            )
        decision = interrupt(
            {
                "type": "refund_approval",
                "account_id": account["account_id"],
                "org": account["org"],
                "amount": eligibility["amount"],
                "charge_date": eligibility["charge_date"],
                "reason": reason,
            }
        )
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        if not approved:
            return json.dumps(
                {
                    "account_id": account["account_id"],
                    "eligible": True,
                    "approved": False,
                    "refund_issued": False,
                    "message": "A human reviewer rejected the refund request.",
                }
            )
        refund_id = record_refund(
            db_path,
            account["account_id"],
            eligibility["amount"],
            reason,
            approved_by="human_reviewer",
            as_of=as_of,
        )
        return json.dumps(
            {
                "account_id": account["account_id"],
                "eligible": True,
                "approved": True,
                "refund_issued": True,
                "refund_id": refund_id,
                "amount": eligibility["amount"],
                "message": (
                    "Human reviewer approved the refund; it is being returned to the "
                    "original payment method."
                ),
            }
        )

    return [search_docs, lookup_account, request_refund]
