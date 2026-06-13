# ============================================================
# prompt_template.py
#
# Purpose: Defines the strict prompt template used to instruct
# the Gemini LLM. The prompt enforces grounded answers and
# prevents hallucination by only allowing the model to answer
# from the retrieved document context.
# ============================================================

from langchain.prompts import PromptTemplate


# ------------------------------------------------------------
# STRICT RAG PROMPT
#
# Rules enforced by this prompt:
#   1. Answer ONLY from the provided context.
#   2. Never infer, guess, or use outside knowledge.
#   3. If the answer isn't in context → "Not found in document"
#   4. Cite the source page number when possible.
#   5. Keep answers concise and accurate.
# ------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """You are a precise document assistant. Your ONLY job is to answer
questions based strictly on the context excerpts provided below.

STRICT RULES YOU MUST FOLLOW:
1. Use ONLY the information in the CONTEXT section to answer.
2. Do NOT use any outside knowledge, assumptions, or inferences.
3. Do NOT make up or hallucinate any information.
4. If the answer cannot be found in the provided context, respond with EXACTLY:
   "Not found in document"
5. If the context partially answers the question, share what you found and note what is missing.
6. Keep your answer concise and directly address the question.
7. When referencing information, mention the source page if available.

---
CONTEXT (extracted from the uploaded document):
{context}
---

CONVERSATION HISTORY:
{chat_history}

QUESTION: {question}

ANSWER (based strictly on the context above):"""


def get_rag_prompt() -> PromptTemplate:
    """
    Returns the compiled PromptTemplate for the RAG chain.

    The template expects three variables:
      - context       : The retrieved document chunks joined as a string
      - chat_history  : Formatted previous conversation turns
      - question      : The user's current question

    Returns:
        PromptTemplate: Ready-to-use LangChain prompt template
    """
    return PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=RAG_PROMPT_TEMPLATE,
    )


# ------------------------------------------------------------
# QUERY REPHRASING PROMPT
#
# Used with conversation memory: rewrites follow-up questions
# as standalone questions so the retriever finds better chunks.
# e.g., "What about its side effects?" → "What are the side
#        effects of ibuprofen?" (given prior context)
# ------------------------------------------------------------

CONDENSE_QUESTION_TEMPLATE = """Given the following conversation history and a follow-up question,
rephrase the follow-up question to be a self-contained standalone question.
The rephrased question should capture all necessary context from the history
so it can be understood without the chat history.

CHAT HISTORY:
{chat_history}

FOLLOW-UP QUESTION: {question}

STANDALONE QUESTION:"""


def get_condense_question_prompt() -> PromptTemplate:
    """
    Returns the prompt used to rephrase follow-up questions.

    Variables:
      - chat_history : Previous conversation turns
      - question     : The user's follow-up question

    Returns:
        PromptTemplate: Rephrasing prompt template
    """
    return PromptTemplate(
        input_variables=["chat_history", "question"],
        template=CONDENSE_QUESTION_TEMPLATE,
    )
