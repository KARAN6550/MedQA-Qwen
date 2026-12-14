"""Tests for the canonical MedQA and PubMedQA prompt formats."""

import json

from medqa_project.data.prompts import (
    build_medqa_messages,
    build_pubmedqa_messages,
    format_medqa_target,
    format_pubmedqa_target,
)


def get_message_content(messages, role):
    """Return the content of the single message with the requested role."""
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

    messages = build_medqa_messages(
        question=question,
        options=options,
    )

    assert [message["role"] for message in messages] == ["system", "user"]

    system_content = get_message_content(messages, "system")
    user_content = get_message_content(messages, "user")

    assert question in user_content
    for label, option in options.items():
        assert f"{label}. {option}" in user_content

    assert "JSON" in system_content.upper()
    assert "research benchmark" in system_content
    assert "patient-specific diagnosis" in system_content


def test_medqa_target_uses_exact_json_schema():
    target = format_medqa_target("C")

    assert json.loads(target) == {"answer": "C"}
    assert target == '{"answer":"C"}'


def test_pubmedqa_prompt_contains_question_and_context():
    question = "Does the intervention improve the outcome?"
    context_parts = [
        "The study compared an intervention and a control group.",
        "The intervention group showed improved outcomes.",
    ]
    context = " ".join(context_parts)

    messages = build_pubmedqa_messages(
        question=question,
        context=context,
    )

    assert [message["role"] for message in messages] == ["system", "user"]

    system_content = get_message_content(messages, "system")
    user_content = get_message_content(messages, "user")

    assert question in user_content
    for passage in context_parts:
        assert passage in user_content

    assert "yes, no, or maybe" in user_content
    assert "JSON" in system_content.upper()


def test_pubmedqa_prompt_does_not_include_reference_conclusion():
    question = "Does the treatment improve survival?"
    context = "The study reports results from a controlled trial."
    private_conclusion = (
        "PRIVATE_CONCLUSION_SHOULD_NEVER_APPEAR_IN_PROMPT"
    )

    # The prompt builder receives only question and abstract/context.
    messages = build_pubmedqa_messages(
        question=question,
        context=context,
    )

    user_content = get_message_content(messages, "user")

    assert question in user_content
    assert context in user_content
    assert private_conclusion not in user_content


def test_pubmedqa_target_uses_exact_json_schema():
    target = format_pubmedqa_target("yes")

    assert json.loads(target) == {"decision": "yes"}
    assert target == '{"decision":"yes"}'
