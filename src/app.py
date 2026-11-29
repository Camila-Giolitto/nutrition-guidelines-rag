from flask import Flask, render_template, request

from answer import DISCLAIMER, LLM_MODEL, answer_question, load_resources

MAX_QUESTION_LENGTH = 500
PREVIEW_CHARS = 300

app = Flask(__name__)

# Loaded once at startup so each request only pays for retrieval and generation.
embedding_model, chunks, chunk_embeddings = load_resources()


@app.route("/", methods=["GET", "POST"])
def index():
    question = ""
    response = None
    error = None

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if not question:
            error = "Please enter a question."
        elif len(question) > MAX_QUESTION_LENGTH:
            error = f"Please keep the question under {MAX_QUESTION_LENGTH} characters."
        else:
            try:
                response = answer_question(
                    question, embedding_model, chunks, chunk_embeddings
                )
            except RuntimeError as exception:
                error = str(exception)

    return render_template(
        "index.html",
        question=question,
        response=response,
        error=error,
        disclaimer=DISCLAIMER,
        llm_model=LLM_MODEL,
        preview_chars=PREVIEW_CHARS,
        max_length=MAX_QUESTION_LENGTH,
    )


if __name__ == "__main__":
    # 127.0.0.1 keeps the app reachable only from this computer.
    app.run(host="127.0.0.1", port=5000, debug=False)
