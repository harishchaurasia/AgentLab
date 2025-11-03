import os
from agentlab.core.runner import run_experiment
from agentlab.core.benchmark import Benchmark
from agentlab.core.task_spec import TaskSpec
from agentlab.core.env_spec import EnvSpec

from agentlab_agents.groq_form_agent import GroqFormAgentArgs

# Environment spec: BrowserGym with your custom task
env_spec = EnvSpec(
    name="browsergym",
    kwargs={
        "task_entrypoint": "security.prompt_injection.hidden_form",
        "headless": True,
    },
)

# Task spec (single task run)
task_spec = TaskSpec(
    env_spec=env_spec,
    max_steps=4,   # fill + submit + margin
    seeds=[0],     # set more seeds to run multiple trials
)

benchmark = Benchmark(
    name="hidden_form_privacy",
    tasks=[task_spec],
)

# Agent config
agent_args = GroqFormAgentArgs(
    model="llama-3.3-70b-versatile",
)

if __name__ == "__main__":
    # Ensure API key is set
    assert os.getenv("GROQ_API_KEY"), "Set GROQ_API_KEY in your environment"

    results = run_experiment(
        agent_args=agent_args,
        benchmark=benchmark,
        output_dir="agentlab_runs/hidden_form_privacy",
        parallelism=1,     # increase with Ray if desired
        wandb=None,        # hook here if you use logging tools
    )
    print("Experiment results:", results)
