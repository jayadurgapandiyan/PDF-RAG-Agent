
import os
import json

from dotenv import load_dotenv
from groq import Groq, AsyncGroq
import chromadb

from pydantic import BaseModel
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing in .env")


# 1. Custom Groq model for DeepEval evaluation

class GroqJudge(DeepEvalBaseLLM):

    def load_model(self):
        return Groq(api_key=GROQ_API_KEY)

    def get_model_name(self):
        return GROQ_MODEL

    def _prepare_messages(self, prompt, schema=None):

        system_message = (
            "You are an AI evaluation judge. "
            "Follow the user's evaluation instructions carefully. "
            "When JSON is requested, return a valid JSON object only."
        )

        if schema is not None:
            schema_json = (
                schema.model_json_schema()
                if hasattr(schema, "model_json_schema")
                else schema.schema()
            )

            prompt += (
                "\n\nReturn a JSON object matching this schema:\n"
                + json.dumps(schema_json)
                + "\nDo not include markdown or explanations outside JSON."
            )

        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]

    def _parse_response(self, output, schema=None):

        if schema is None:
            return output

        data = json.loads(output)

        if hasattr(schema, "model_validate"):
            return schema.model_validate(data)

        return schema.parse_obj(data)

    def generate(self, prompt: str, schema=None):

        client = self.load_model()

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=self._prepare_messages(prompt, schema),
            temperature=0,
            response_format=(
                {"type": "json_object"} if schema is not None else {"type": "text"}
            )
        )

        output = response.choices[0].message.content

        return self._parse_response(output, schema)

    async def a_generate(self, prompt: str, schema=None):

        client = AsyncGroq(api_key=GROQ_API_KEY)

        response = await client.chat.completions.create(
            model=GROQ_MODEL,
            messages=self._prepare_messages(prompt, schema),
            temperature=0,
            response_format=(
                {"type": "json_object"} if schema is not None else {"type": "text"}
            )
        )

        output = response.choices[0].message.content

        return self._parse_response(output, schema)


# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="pdf_documents")


# 3. Retrieve relevant chunks
def retrieve_context(question, top_k=3):

    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    contexts = []

    for document, metadata in zip(documents, metadatas):
        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")

        contexts.append(
            f"Source: {source}, Page: {page}\n{document}"
        )

    return contexts


# 4. Generate answer using Groq
def generate_answer(question, contexts):

    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a document question-answering assistant.

Answer the question using only the supplied context.
Give a clear, direct answer in one complete sentence.
Do not add JSON, unrelated explanations, or unsupported facts.
If the answer is unavailable, say:
"The information is not available in the provided documents."

Context:
{context_text}

Question:
{question}

Answer:
"""

    groq_client = Groq(api_key=GROQ_API_KEY)

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content


# 5. Prepare golden test dataset
test_data = [
    {
        "input": "What is the contract number?",
        "expected_output": "The contract number is CON-2026-0042."
    },
    {
        "input": "What is the invoice amount?",
        "expected_output": "The invoice amount is 59,000 INR."
    }
]


# 6. Run RAG and create DeepEval test cases
test_cases = []

for item in test_data:

    question = item["input"]

    print("\nQuestion:", question)

    contexts = retrieve_context(question)

    answer = generate_answer(question, contexts)

    print("RAG Answer:", answer)

    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=item["expected_output"],
        retrieval_context=contexts
    )

    test_cases.append(test_case)


# 7. Configure DeepEval metrics
judge = GroqJudge()

metrics = [
    AnswerRelevancyMetric(
        threshold=0.7,
        model=judge,
        include_reason=True
    ),
    FaithfulnessMetric(
        threshold=0.7,
        model=judge,
        include_reason=True
    ),
    ContextualPrecisionMetric(
        threshold=0.7,
        model=judge,
        include_reason=True
    ),
    ContextualRecallMetric(
        threshold=0.7,
        model=judge,
        include_reason=True
    )
]


# 8. Execute evaluation
print("\n========== DEEPEVAL RESULTS ==========")

for case in test_cases:

    print("\nQuestion:", case.input)

    for metric in metrics:

        metric.measure(case)

        status = (
            "PASS"
            if metric.is_successful()
            else "FAIL"
        )

        print("\nMetric:", metric.__class__.__name__)
        print("Score:", round(metric.score, 3))
        print("Status:", status)
        print("Reason:", metric.reason)

print("\n========== EVALUATION COMPLETED ==========")
