"""
backend/prompt_templates.py
Standardized prompt formatting for all 5 models.
Every model receives IDENTICAL content — only wrapper syntax differs.
"""

SYSTEM_PROMPT = (
    "You are a helpful Smart City assistant. "
    "Answer citizen queries accurately and concisely."
)

USER_TEMPLATE = (
    "Answer the following citizen query in 2-4 clear sentences. "
    "Be factual and direct.\n\n"
    "Query: {query}\n\n"
    "Answer:"
)

JUDGE_TEMPLATE = """You are an impartial evaluator assessing the quality of a Smart City assistant's response.

Original Query: {query}

Ground Truth Answer: {ground_truth}

Model Response: {response}

Score the response on the following rubric. Reply with ONLY a JSON object — no explanation.

Rubric:
- factual_accuracy (1-5):  Is the answer factually correct compared to the ground truth?
- relevance (1-5):         Does the answer directly address the query?
- clarity (1-5):           Is the answer easy to understand?
- completeness (1-5):      Does it cover all key points in the ground truth?

Reply format (JSON only):
{{"factual_accuracy": X, "relevance": X, "clarity": X, "completeness": X}}
"""


def build_user_prompt(query: str) -> str:
    """Returns the standardized user prompt for a given query."""
    return USER_TEMPLATE.format(query=query)


def build_judge_prompt(query: str, ground_truth: str, response: str) -> str:
    """Returns the LLM-as-Judge evaluation prompt."""
    return JUDGE_TEMPLATE.format(
        query=query,
        ground_truth=ground_truth,
        response=response,
    )
