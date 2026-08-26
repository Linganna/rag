"""
Generation layer using HuggingFace transformers (free, local).
Default: google/flan-t5-base — instruction-tuned, lightweight, runs on CPU.

To use a larger model, change llm_model in settings, e.g.:
  - google/flan-t5-large
  - google/flan-t5-xl (needs more RAM)
  - any GGUF model via llama-cpp-python
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Answer the question based only on the context below.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

#Instructions:
can you please summerize the answer 

Question: {question}

Answer:"""


class Generator:
    def __init__(self):
        logger.info(f"Loading LLM: {settings.llm_model}")
        tokenizer = AutoTokenizer.from_pretrained(settings.llm_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(settings.llm_model)
        self._pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,
        )

    def generate(self, question: str, context_chunks: list[dict]) -> str:
        """Generate an answer grounded in retrieved context chunks."""
        if not context_chunks:
            return "No relevant context found. Please index some documents first."

        context = "\n\n---\n\n".join(c["text"] for c in context_chunks)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        output = self._pipe(prompt)
        return output[0]["generated_text"].strip()
