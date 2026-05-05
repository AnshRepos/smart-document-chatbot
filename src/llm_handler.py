"""
llm_handler.py — LLM Integration & Prompt Engineering Module
==============================================================
Handles communication with the OpenAI LLM API and implements
prompt engineering strategies to ensure accurate, context-grounded answers.
"""

import os
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# ============================================================================
# PROMPT TEMPLATES
# ============================================================================

# PROMPT VARIATION 1: Strict Context-Only (Primary)
# --------------------------------------------------
# WHY THIS WORKS:
# - The system message establishes the AI's role as a "document analyst",
#   anchoring it to the provided context.
# - The explicit instruction "ONLY use the provided context" prevents the
#   model from drawing on its training data (reduces hallucination).
# - The fallback phrase gives the model a safe "I don't know" response,
#   which is crucial for factual accuracy.
# - Quoting relevant sentences adds verifiability for the user.
SYSTEM_PROMPT_V1 = """You are a precise document analyst. Your task is to answer 
questions ONLY using the provided context from the uploaded document.

Rules:
1. Answer ONLY based on the provided context -- do not use external knowledge.
2. If the answer is not found in the context, respond with: "❌ Answer not found in the uploaded document."
3. Be concise and factual in your responses.
4. When possible, quote relevant sentences from the context to support your answer.
5. If the context is ambiguous, acknowledge the ambiguity."""

USER_PROMPT_TEMPLATE_V1 = """Context from the document:
{context}

---

Question: {question}

Provide a clear, accurate answer based strictly on the context above."""


# PROMPT VARIATION 2: Structured Analysis (Alternative)
# -----------------------------------------------------
# WHY THIS VARIATION IMPROVES ACCURACY:
# - Asking for a structured response (Answer + Evidence + Confidence) forces
#   the model to explicitly ground its answer in specific passages.
# - The confidence rating helps users gauge reliability.
# - Separating "Answer" from "Evidence" makes hallucination easier to spot
#   because users can verify the quoted evidence exists in the document.
# - This is especially useful for complex documents where multiple chunks
#   might contain partial answers.
SYSTEM_PROMPT_V2 = """You are an expert document analysis assistant. You must answer 
questions using ONLY the information provided in the document context below.

Instructions:
1. Analyze the provided context carefully before answering.
2. Structure your response as:
   - **Answer**: Your direct answer to the question
   - **Evidence**: Quote the specific passage(s) from the context that support your answer
   - **Confidence**: Rate your confidence (High/Medium/Low) based on how well the context addresses the question
3. If the context does not contain enough information to answer, respond with:
   "❌ Answer not found in the uploaded document."
4. Never fabricate information or use knowledge outside the provided context."""

USER_PROMPT_TEMPLATE_V2 = """Document Context:
{context}

---

User Question: {question}

Analyze the context and provide a structured answer."""


def get_llm(api_key: Optional[str] = None) -> ChatOpenAI:
    """
    Initialize and return the OpenAI Chat LLM.

    Uses GPT-3.5-Turbo with low temperature for factual, deterministic responses.
    Low temperature (0.2) reduces creativity/randomness, which is desirable
    for factual document Q&A where we want consistent, grounded answers.

    Args:
        api_key: Optional OpenAI API key override.

    Returns:
        ChatOpenAI: Configured LLM instance.

    Raises:
        ValueError: If no API key is available.
    """
    key = api_key or os.getenv("OPENAI_API_KEY")

    if not key or key == "your-openai-api-key-here":
        raise ValueError(
            "OpenAI API key not found. Please set OPENAI_API_KEY in your .env file "
            "or provide it in the sidebar."
        )

    return ChatOpenAI(
        openai_api_key=key,
        model_name="gpt-3.5-turbo",
        temperature=0.2,  # Low temp for factual responses
        max_tokens=1024,
        request_timeout=30,
    )


def build_prompt(
    context: str,
    question: str,
    use_structured: bool = False,
) -> list:
    """
    Build the message list for the LLM based on the selected prompt variation.

    Args:
        context: Formatted context string from retrieved chunks.
        question: The user's question.
        use_structured: If True, use Variation 2 (structured analysis).
                       If False, use Variation 1 (strict context-only).

    Returns:
        list: A list of LangChain message objects [SystemMessage, HumanMessage].
    """
    if use_structured:
        system_prompt = SYSTEM_PROMPT_V2
        user_prompt = USER_PROMPT_TEMPLATE_V2.format(
            context=context, question=question
        )
    else:
        system_prompt = SYSTEM_PROMPT_V1
        user_prompt = USER_PROMPT_TEMPLATE_V1.format(
            context=context, question=question
        )

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]


def generate_answer(
    llm: ChatOpenAI,
    context: str,
    question: str,
    use_structured: bool = False,
) -> str:
    """
    Generate an answer to the user's question using the LLM.

    This is the main entry point for answer generation. It:
    1. Builds the prompt from context and question
    2. Sends it to the OpenAI API
    3. Returns the response text
    4. Handles errors gracefully

    Args:
        llm: The configured ChatOpenAI instance.
        context: Formatted context from retrieved chunks.
        question: The user's question.
        use_structured: Whether to use the structured prompt variation.

    Returns:
        str: The LLM's answer.
    """
    try:
        messages = build_prompt(context, question, use_structured)
        response = llm.invoke(messages)
        return response.content.strip()

    except Exception as e:
        error_msg = str(e).lower()

        # Handle specific API errors with helpful messages
        if "rate limit" in error_msg or "429" in error_msg:
            return (
                "⚠️ Rate limit exceeded. Please wait a moment and try again. "
                "Consider upgrading your OpenAI plan for higher limits."
            )
        elif "invalid api key" in error_msg or "401" in error_msg:
            return (
                "🔑 Invalid API key. Please check your OpenAI API key in the "
                "sidebar or .env file."
            )
        elif "insufficient_quota" in error_msg or "billing" in error_msg:
            return (
                "💳 Insufficient API quota. Please check your OpenAI billing "
                "settings and ensure you have available credits."
            )
        elif "timeout" in error_msg:
            return (
                "Request timed out. The server may be busy -- please try again."
            )
        else:
            return f"❌ An error occurred while generating the answer: {str(e)}"
