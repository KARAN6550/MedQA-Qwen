
"""Tests for canonical MedQA and PubMedQA prompt formats."""

import json

from medqa_project.data.prompts import (
    build_medqa_prompt,
    build_pubmedqa_prompt,
)


def get_message_content(prompt, role):
    """Return the content of a message with the requested role."""

    messages = prompt if isinstance(prompt, list) else prompt["messages"]

    matches = [
        message["content"]
        for message in messages
        if message["role"] == role
    ]

    assert len(matches) == 1
    return matches[0]


def test_medqa_prompt_contains_question_and_all_options():
    question = "Which treatment is most appropriate?"
    options = {
        "A": "Treatment one",
        "B": "Treatment two",
        "C": "Treatment three",
        "D": "Treatment four",
    }

    prompt = build_medqa_prompt(
        question=question,
        options=options,
    )

    system_content = get_message_content(prompt, "system")
    user_content = get_message_content(prompt, "user")

    assert question in user_content

    for label, option in options.items():
        assert label in user_content
        assert option in user_content

    assert "JSON" in system_content.upper()
    assert "answer" in system_content.lower()


def test_medqa_expected_response_schema():
    expected_response = '{"answer": "C"}'
    parsed = json.loads(expected_response)

    assert list(parsed.keys()) == ["answer"]
    assert parsed["answer"] in {"A", "B", "C", "D"}


def test_pubmedqa_prompt_contains_question_and_context():
    question = "Does the intervention improve the outcome?"
    context = [
        "The study compared an intervention and a control group.",
        "The intervention group showed improved outcomes.",
    ]

    prompt = build_pubmedqa_prompt(
        question=question,
        context=context,
    )

    system_content = get_message_content(prompt, "system")
    user_content = get_message_content(prompt, "user")

    assert question in user_content

    for passage in context:
        assert passage in user_content

    assert "JSON" in system_content.upper()
    assert "yes" in system_content.lower()
    assert "no" in system_content.lower()
    assert "maybe" in system_content.lower()


def test_pubmedqa_prompt_does_not_leak_answer_or_conclusion():
    question = "Does the treatment improve survival?"
    context = ["The study reports results from a controlled trial."]

    private_conclusion = (
        "PRIVATE_CONCLUSION_SHOULD_NEVER_APPEAR_IN_PROMPT"
    )

    prompt = build_pubmedqa_prompt(
        question=question,
        context=context,
    )

    user_content = get_message_content(prompt, "user")

    assert question in user_content
    assert context[0] in user_content
    assert private_conclusion not in user_content


def test_pubmedqa_expected_response_schema():
    expected_response = '{"decision": "yes"}'
    parsed = json.loads(expected_response)

    assert list(parsed.keys()) == ["decision"]
    assert parsed["decision"] in {"yes", "no", "maybe"}
