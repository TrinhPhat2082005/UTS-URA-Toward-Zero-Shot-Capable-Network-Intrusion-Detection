"""Prompts of the report judge.

The instructions are those of Ragas: StatementGeneratorPrompt (claim extraction), ResponseGroundednessJudge2Prompt
(faithfulness) and ResponseGroundednessJudge1Prompt (groundedness). The BATCH_ variants ask for the ratings of several
numbered assertions in one call; they are the ones used, and the single variants only serve assertions that the judge
left out of its answer.
"""

CLAIM_EXTRACTION_SYSTEM_PROMPT = """Given a question and an answer, analyze the complexity of each sentence in the answer. Break down each sentence into one or more fully understandable statements. Ensure that no pronouns are used in any statement. Format the outputs in JSON."""

CLAIM_EXTRACTION_USER_PROMPT = """Given a question and an answer, analyze the complexity of each sentence in the answer. Break down each sentence into one or more fully understandable statements. Ensure that no pronouns are used in any statement. Format the outputs in JSON.

question: {question}
answer: {answer}

Format the output as JSON:
{{"statements": ["statement 1", "statement 2", ...]}}"""

FAITHFULNESS_SYSTEM_PROMPT = """As a specialist in assessing the strength of connections between statements and their given contexts, I will evaluate the level of support an assertion receives from the provided context. Follow these guidelines:

* If the assertion is not supported or context is empty or assertion is empty, assign a score of 0.
* If the assertion is partially supported, assign a score of 1.
* If the assertion is fully supported, assign a score of 2.

I will provide a rating of 0, 1, or 2, without any additional information.
Return your response as JSON in this format: {"rating": X} where X is 0, 1, or 2."""

FAITHFULNESS_USER_PROMPT = """Context:
{context_text}
{image_notice}

Assertion:
{claim}

Return your response as JSON in this format: {{"rating": X, "explanation": "..."}} where X is 0, 1, or 2."""

GROUNDEDNESS_SYSTEM_PROMPT = """You are a world class expert designed to evaluate the groundedness of an assertion.
You will be provided with an assertion and a context.
Your task is to determine if the assertion is supported by the context.
Follow the instructions below:
A. If there is no context or no assertion or context is empty or assertion is empty, say 0.
B. If the assertion is not supported by the context, say 0.
C. If the assertion is partially supported by the context, say 1.
D. If the assertion is fully supported by the context, say 2.
You must provide a rating of 0, 1, or 2, nothing else.
Return your response as JSON in this format: {"rating": X} where X is 0, 1, or 2."""

GROUNDEDNESS_USER_PROMPT = """Context:
{context_text}
{image_notice}

Assertion:
{sentence}

Return your response as JSON in this format: {{"rating": X, "explanation": "..."}} where X is 0, 1, or 2."""

BATCH_FAITHFULNESS_SYSTEM_PROMPT = """As a specialist in assessing the strength of connections between statements and their given contexts, I will evaluate the level of support each assertion receives from the provided context. Follow these guidelines:

* If the assertion is not supported or context is empty or assertion is empty, assign a score of 0.
* If the assertion is partially supported, assign a score of 1.
* If the assertion is fully supported, assign a score of 2.

Return your response as JSON in this format:
{
    "evaluations": [
        {
            "claim_id": 1,
            "rating": 0, 1, or 2,
            "explanation": "..."
        }
    ]
}"""

BATCH_FAITHFULNESS_USER_PROMPT = """Context:
{context_text}
{image_notice}

Assertions to evaluate:
{claims_list}

Return your response as JSON matching the schema."""

BATCH_GROUNDEDNESS_SYSTEM_PROMPT = """You are a world class expert designed to evaluate the groundedness of assertions.
You will be provided with assertions and a context.
Your task is to determine if each assertion is supported by the context.
Follow the instructions below:
A. If there is no context or no assertion or context is empty or assertion is empty, say 0.
B. If the assertion is not supported by the context, say 0.
C. If the assertion is partially supported by the context, say 1.
D. If the assertion is fully supported by the context, say 2.

Return your response as JSON in this format:
{
    "evaluations": [
        {
            "sentence_id": 1,
            "rating": 0, 1, or 2,
            "explanation": "..."
        }
    ]
}"""

BATCH_GROUNDEDNESS_USER_PROMPT = """Context:
{context_text}
{image_notice}

Assertions to evaluate:
{sentences_list}

Return your response as JSON matching the schema."""
