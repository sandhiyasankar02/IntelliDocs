
import os
from dotenv import load_dotenv
from google import genai

from vector_store import retrieve_documents, get_all_documents

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found.")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"


def ask_gemini(prompt):
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )
    return response.text or "I couldn't generate an answer."


def format_history(history):
    if not history:
        return "No previous conversation."

    recent = history[-8:]

    return "\n".join(
        f"{message['role']}: {message['content']}"
        for message in recent
    )


def is_summary_question(question):
    keywords = [
        "summarize", "summary", "summarise",
        "overview", "whole document",
        "entire document", "whole pdf",
        "entire pdf", "summarize the pdf",
        "explain the document"
    ]

    question = question.lower()

    return any(word in question for word in keywords)


def get_chunk_text(chunk):
    return (
        f"Document: {chunk.get('document_name', 'Unknown')}\n"
        f"Page: {chunk.get('page_number', 'Unknown')}\n"
        f"Content:\n{chunk.get('text', '')}"
    )


def create_search_query(question, history):
    """
    Rewrite only follow-up questions.
    Keep the original question as a retrieval query too.
    """

    follow_up_words = [
        "it", "this", "that", "these", "those",
        "explain more", "tell me more",
        "what about", "elaborate",
        "how about", "why is that"
    ]

    lower_question = question.lower()

    is_follow_up = any(
        word in lower_question for word in follow_up_words
    )

    if not history or not is_follow_up:
        return question

    prompt = f"""
You are a document search query assistant.

Previous conversation:
{history}

Current user question:
{question}

Convert the current question into a clear standalone
search query using the previous conversation.

Do not answer the question.
Return only the search query.
"""

    try:
        rewritten = ask_gemini(prompt).strip()
        return rewritten if rewritten else question
    except Exception:
        return question


def retrieve_relevant_chunks(question, history, top_k):
    """
    Search using both the original question and
    the rewritten follow-up question.

    This helps avoid losing important keywords.
    """

    search_query = create_search_query(question, history)

    queries = [question]

    if search_query.lower() != question.lower():
        queries.append(search_query)

    collected = {}

    for query in queries:
        try:
            results = retrieve_documents(
                query,
                top_k=max(top_k * 3, 10)
            )

            for result in results:
                text = result.get("text", "")
                document = result.get("document_name", "")
                page = result.get("page_number", "")

                key = (document, page, text)

                score = float(result.get("score", 0))

                if key not in collected:
                    collected[key] = result
                elif score > float(collected[key].get("score", 0)):
                    collected[key] = result

        except Exception as error:
            print("Retrieval error:", error)

    ranked_results = sorted(
        collected.values(),
        key=lambda item: float(item.get("score", 0)),
        reverse=True
    )

    return ranked_results[:top_k]


def summarize_all_chunks(chunks, style, length):
    if not chunks:
        return (
            "No readable PDF content was found. "
            "Please upload and process your PDF again."
        )

    batch_size = 8
    summaries = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        context = "\n\n".join(
            get_chunk_text(chunk) for chunk in batch
        )

        prompt = f"""
You are IntelliDocs, an accurate PDF assistant.

Summarize the following PDF content.

Response style: {style}
Response length: {length}

Include the important:
1. Topics
2. Concepts
3. Definitions
4. Explanations
5. Examples
6. Findings
7. Advantages and disadvantages, if mentioned
8. Conclusions

IMPORTANT:
- Use only the supplied PDF content.
- Preserve important technical terms.
- Do not invent information.
- Do not skip important sections.
- Mention document names and page numbers.

PDF CONTENT:

{context}

Write an organized summary.
"""

        summaries.append(ask_gemini(prompt))

    combined = "\n\n".join(summaries)

    final_prompt = f"""
You are IntelliDocs.

Create one complete summary of the uploaded PDF
using the section summaries below.

Response style: {style}
Response length: {length}

Organize the summary with suitable headings.
Include important concepts, definitions, explanations,
examples and conclusions.

Do not add facts that are not in the summaries.

SECTION SUMMARIES:

{combined}
"""

    return ask_gemini(final_prompt)


def generate_answer(
    question,
    conversation_history=None,
    response_style="Friendly",
    response_length="Detailed",
    top_k=5
):

    history = format_history(conversation_history)

    try:
        # Get every indexed PDF chunk for full summaries.
        if is_summary_question(question):
            chunks = get_all_documents()

            return summarize_all_chunks(
                chunks,
                response_style,
                response_length
            )

        # Retrieve information from the uploaded PDFs.
        results = retrieve_relevant_chunks(
            question,
            history,
            top_k
        )

        if not results:
            return (
                "I couldn't find information related to this "
                "question in your uploaded PDFs.\n\n"
                "Please check whether the PDF was successfully "
                "processed and indexed."
            )

        context = "\n\n".join(
            get_chunk_text(result) for result in results
        )

        prompt = f"""
You are IntelliDocs, a friendly and intelligent
AI assistant that answers questions about uploaded PDFs.

CONVERSATION HISTORY:
{history}

USER'S CURRENT QUESTION:
{question}

RESPONSE STYLE:
{response_style}

RESPONSE LENGTH:
{response_length}

INFORMATION RETRIEVED FROM UPLOADED PDFS:
{context}

IMPORTANT INSTRUCTIONS:

1. Answer the user's question using the retrieved PDF content.
2. Treat the uploaded PDF as the main source of information.
3. Understand follow-up questions using conversation history.
4. If the user says "explain more", expand on the previous topic.
5. If the user asks "what is it?", understand what "it" refers to.
6. Explain technical concepts in simple language.
7. Preserve important terms and definitions from the PDF.
8. Do not invent facts, examples, page numbers or references.
9. If the PDF does not contain the requested information,
   clearly say that it was not found in the retrieved content.
10. If multiple documents contain relevant information,
    use all relevant retrieved content.
11. Mention document names and page numbers when available.
12. Avoid unnecessary introductions.

Give a direct, accurate and useful answer.

ANSWER:
"""

        return ask_gemini(prompt)

    except Exception as error:
        print("Answer generation error:", error)

        return (
            "Sorry, I encountered an error while answering "
            "your question. Please try again."
        )
