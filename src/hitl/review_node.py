

from langgraph.types import interrupt, Command
from langsmith import traceable

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.graph.state import AgentState


@traceable(name="hitl_review_node", run_type="chain")
def hitl_node(state: AgentState) -> dict:
    """
    Pauses graph execution for human review.

    Surfaces the agent output to the reviewer via LangGraph interrupt.
    The graph is checkpointed here — resumes when the reviewer responds.

    LangSmith traces:
        - agent_output shown to reviewer
        - decision received (approved / revised)
        - feedback if revised
        - which node the graph routes to next
    """
    agent_output = state.get("agent_output", "")
    stage        = state.get("stage", "")
    criticality  = state.get("criticality", "mild")
    symptoms     = state.get("symptoms", "")

    # Pause the graph and surface the review payload to the caller.
    # The caller (Streamlit or CLI) receives this dict and shows it to the human.
    human_decision = interrupt({
        "type":        "hitl_review",
        "agent_output": agent_output,
        "stage":        stage,
        "criticality":  criticality,
        "symptoms":     symptoms,
        "instructions": (
            "Review the agent output above.\n"
            "Approve to send to user, or provide feedback for revision."
        ),
    })

    # Graph resumes here after the human responds.
    # human_decision is the dict passed via Command(resume=...) by the caller.
    decision = human_decision.get("decision", "approve").lower()
    feedback = human_decision.get("feedback", "")

    messages = state.get("messages", [])

    if decision in ("approve", "a"):
        messages.append("[HITL] Approved by human reviewer.")
        return {
            "hitl_approved": True,
            "hitl_feedback": "",
            "messages":      messages,
            "stage":         "hitl_approved",
        }

    messages.append(f"[HITL] Revision requested: {feedback}")
    return {
        "hitl_approved": False,
        "hitl_feedback": feedback,
        "messages":      messages,
        "stage":         f"hitl_revise_{stage}",
    }