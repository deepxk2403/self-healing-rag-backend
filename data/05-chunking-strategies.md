# Chunking Strategies for RAG

Before documents can be retrieved, they must be split into smaller pieces called chunks.
Chunking has a large effect on retrieval quality, often more than people expect.

## Why chunk at all

A whole document is usually too large to be a good unit of retrieval. If you embed an
entire report as one vector, its meaning becomes blurred and the system cannot point to
the specific paragraph that answers a question. Splitting the document into smaller
chunks lets retrieval find the exact relevant passage and keeps each chunk focused on a
single idea.

## Choosing a chunk size

Chunk size is a trade-off. Chunks that are too small lose context and may not contain a
complete thought. Chunks that are too large dilute the meaning and can pull in irrelevant
text alongside the relevant part. A common starting point is a few hundred tokens per
chunk with a small overlap between neighboring chunks so that a sentence split across a
boundary is not lost.

## Splitting at natural boundaries

How you split matters as much as how big the chunks are. A recursive character splitter
tries to break text at natural boundaries first — paragraphs, then sentences, then words
— before resorting to a hard cut. This keeps chunks readable and semantically coherent,
which improves both retrieval and the quality of the generated answer.

Good chunking ensures that when the system retrieves a passage, it is a self-contained,
meaningful unit rather than a fragment cut off mid-thought.
