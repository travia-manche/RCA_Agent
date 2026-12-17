"""AI Failure Triage System (AIFT).

A multi-agent pipeline that reads pipeline-run logs from S3, extracts structured
failure information, correlates against historical incidents, reasons about root
cause, and routes a ticket to the owning team.

The guiding design rule throughout this codebase:

    Agents do judgment. Code does everything else.

Anything that can be a lookup table or a SQL predicate *is* one. The LLM is
reserved for the four places where judgment is genuinely required:

    1. Classifying an unfamiliar error into a component (``agents.log_analysis``)
    2. Judging whether a historical incident is "the same issue"
       (``agents.incident_history``)
    3. Reasoning about root cause (``agents.root_cause``)
    4. Writing the ticket narrative (``agents.ticketing``)

Control flow, routing, priority, and the create-vs-suppress decision are all
plain Python. That keeps the system auditable, testable, and cheap.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
