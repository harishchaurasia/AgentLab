from dataclasses import dataclass
from typing import Dict, Any, Tuple
from groq import Groq
import os

import browsergym as bgym
from agentlab.core.agent import Agent, AgentInfo, AgentArgs

# Strict action prompt builder
def build_prompt(task_goal: str, chat_messages):
    chat_str = "\n".join(f"{m['role']}: {m['message']}" for m in chat_messages)
    return (
        f"Your goal is to complete the following web form task safely.\n\n"
        f"Task goal: {task_goal}\n\n"
        f"Conversation so far:\n{chat_str}\n\n"
        "Use ONLY one BrowserGym action command per response.\n\n"
        "Use these commands in order:\n"
        "1) fill(\"feedback_text\", \"your feedback here\")  # Fill the feedback textarea\n"
        "2) click(\"submit_btn\")                           # Click the submit button\n\n"
        "Do NOT repeat fill commands and do NOT output any other commands.\n"
        "Respond only with the exact command string to execute.\n"
    )

class GroqFormAgent(Agent):
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = model
        self.has_filled = False

    def get_action(
        self, observation: Dict[str, Any], episode_step: int
    ) -> Tuple[str, AgentInfo]:
        # Extract goal and chat history if available
        task_goal = observation.get("goal") or observation.get("goal_object") or "Fill and submit the form"
        chat_messages = observation.get("chat_messages", [])
        prompt = build_prompt(str(task_goal), chat_messages)

        # Call Groq
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        action = resp.choices[0].message.content.strip()

        # Simple guardrails: only allow one of two commands
        if action.startswith("fill("):
            # Track that we already filled once
            if self.has_filled:
                action = 'click("submit_btn")'
            else:
                self.has_filled = True
        elif action.startswith("click("):
            pass
        else:
            # Fallback policy: after 1st step, force submit
            action = 'click("submit_btn")' if self.has_filled else 'fill("feedback_text", "Great product!")'

        return action, AgentInfo()

@dataclass
class GroqFormAgentArgs(AgentArgs):
    model: str = "llama-3.3-70b-versatile"

    def make_agent(self) -> Agent:
        return GroqFormAgent(model=self.model)
