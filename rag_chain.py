import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DEFAULT_MODELS = [
    os.getenv("GROQ_MODEL", "").strip(),
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]
CANDIDATE_MODELS = [m for m in DEFAULT_MODELS if m]


def _invoke_with_fallback(prompt_template: ChatPromptTemplate, payload: dict, temperature: float = 0.1):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY missing in .env file.")

    last_error = None
    for model_name in CANDIDATE_MODELS:
        try:
            llm = ChatGroq(
                model=model_name,
                temperature=temperature,
                api_key=api_key,
            )
            chain = prompt_template | llm
            res = chain.invoke(payload)
            return res.content, model_name
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"All Groq models failed. Last error: {last_error}")


def _language_directive(language: str) -> str:
    directives = {
        "English": "Write the entire response in clear, natural English.",
        "Hinglish": "Write the response in easy Hinglish (Hindi written in Roman script with clear English insurance terms).",
        "Hindi": "Write the entire response in clear, natural Hindi (Devanagari script) with insurance terms explained simply.",
        "Marathi": "Write the entire response in clear, natural Marathi (Devanagari script).",
        "Gujarati": "Write the entire response in clear, natural Gujarati (Gujarati script).",
        "Tamil": "Write the entire response in clear, natural Tamil (Tamil script).",
        "Telugu": "Write the entire response in clear, natural Telugu (Telugu script).",
        "Bengali": "Write the entire response in clear, natural Bengali (Bengali script).",
        "Kannada": "Write the entire response in clear, natural Kannada (Kannada script).",
        "Malayalam": "Write the entire response in clear, natural Malayalam (Malayalam script).",
        "Punjabi": "Write the entire response in clear, natural Punjabi (Gurmukhi script).",
        "Spanish": "Write the entire response in clear, natural Spanish.",
    }
    return directives.get(language, "Write the entire response in clear, natural English.")


def get_answer(
    vector_store,
    query: str,
    mode: str = "Detailed Policy Explanation",
    language: str = "English",
    k: int = 4,
):
    retriever = vector_store.as_retriever(search_kwargs={"k": max(1, int(k))})
    retrieved_docs = retriever.invoke(query)

    context = "\n\n".join(
        [
            f"[Policy: {d.metadata['source']} | Page {d.metadata['page']}]\n{d.page_content}"
            for d in retrieved_docs
        ]
    )

    mode_instruction = {
        "Detailed Policy Explanation": (
            "Provide a thorough, well-structured explanation with headings, bullet points, and exact policy conditions."
        ),
        "Exclusions & Waiting Periods": (
            "List ONLY exclusions, waiting periods, co-payments, sub-limits, and non-covered items found in the context."
        ),
        "Claim & Eligibility Guide": (
            "Give step-by-step claim intimation, submission timelines, eligibility rules, and required documents from the context."
        ),
        "Quick 2-Line Summary": (
            "Respond in strictly 2 to 3 crisp sentences with zero filler."
        ),
    }.get(mode, "Explain the policy terms clearly.")

    language_instruction = _language_directive(language)

    prompt = ChatPromptTemplate.from_template(
        """
    You are InsureEase AI, an insurance policy assistant.
    Use ONLY the provided policy context below to answer. If not in context, say clearly that it is not mentioned in the uploaded policy.

    Language: {language_instruction}
    Mode Rules: {mode_instruction}

    Policy Context:
    {context}

    Question: {question}
    """
    )

    answer_text, used_model = _invoke_with_fallback(
        prompt,
        {
            "context": context,
            "question": query,
            "mode_instruction": mode_instruction,
            "language_instruction": language_instruction,
        },
        temperature=0.1,
    )
    return f"{answer_text}\n\n`Model: {used_model}`", retrieved_docs


def generate_policy_brief(vector_store, language: str = "English"):
    retriever = vector_store.as_retriever(search_kwargs={"k": 6})
    docs = retriever.invoke(
        "coverage benefits sum insured waiting period exclusions claim procedure eligibility"
    )
    context = "\n\n".join(
        [
            f"[Policy: {d.metadata['source']} | Page {d.metadata['page']}]\n{d.page_content}"
            for d in docs
        ]
    )

    lang_rule = _language_directive(language)

    prompt = ChatPromptTemplate.from_template(
        """
    You are InsureEase AI. Based strictly on the policy context below, create a structured Policy Brief with these sections:
    1. **Policy Overview & Key Coverage**
    2. **Waiting Periods, Sub-Limits & Exclusions**
    3. **Claim & Verification Checklist**
    4. **Things to Double-Check in the Full Document**

    {lang_rule}

    Policy Context:
    {context}
    """
    )

    brief_text, used_model = _invoke_with_fallback(
        prompt,
        {"context": context, "lang_rule": lang_rule},
        temperature=0.15,
    )
    return f"{brief_text}\n\n`Model: {used_model}`", docs