# Embeddings and Vector Search

Embeddings are the foundation of modern retrieval. An embedding is a way of turning a
piece of text into a list of numbers — a vector — that captures its meaning. Texts with
similar meanings produce vectors that sit close together in this numeric space, even if
they use different words.

## How embeddings enable search

Traditional keyword search matches exact words. If a document says "automobile" and the
user searches for "car," keyword search may miss it. Embeddings solve this by comparing
meaning rather than surface words. Because "car" and "automobile" have similar
embeddings, a search for one can find the other.

To search with embeddings, the system converts every document chunk into a vector ahead
of time and stores those vectors in a vector database. When a question arrives, the
question is also converted into a vector, and the database returns the chunks whose
vectors are closest to it. Closeness is usually measured with cosine similarity, which
compares the angle between two vectors.

## Choosing an embedding model

Embedding models vary in size and quality. Larger models often produce more accurate
vectors but cost more and can be slower. Smaller open models, such as the BGE family,
run locally on ordinary hardware, are free to use, and keep data private because no text
leaves the machine. For many applications a small local model offers an excellent
balance of quality, cost, and privacy.

Embeddings are what let a RAG system find relevant passages by meaning, which is why
they are central to retrieval.
