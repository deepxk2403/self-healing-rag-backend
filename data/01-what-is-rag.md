# What Is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation, or RAG, is a technique that combines a large language
model with an external knowledge source. Instead of relying only on what the model
learned during training, a RAG system first retrieves relevant documents from a
knowledge base and then uses them to generate an answer.

The core idea is simple: retrieve, then generate. When a user asks a question, the
system searches a collection of documents for the most relevant passages, places those
passages into the model's prompt as context, and asks the model to answer using that
context.

## Why RAG matters

Plain language models have two well-known weaknesses. First, they can hallucinate —
producing confident but incorrect answers when they are unsure. Second, they have no
knowledge of private or recent information that was not part of their training data,
such as a company's internal documents.

RAG addresses both problems. By grounding answers in retrieved documents, the model's
output stays anchored to real, verifiable sources. And because the knowledge base can be
updated at any time without retraining the model, RAG makes it easy to work with private
or frequently changing information.

## A typical RAG pipeline

1. Split documents into small chunks and store them in a vector database.
2. When a question arrives, retrieve the most relevant chunks.
3. Optionally rerank the retrieved chunks for precision.
4. Generate an answer from the model using the retrieved context.

RAG has become one of the most common patterns for building question-answering systems
over private document collections.
