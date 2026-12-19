# How Retrieval-Augmented Generation Systems Work

Retrieval-augmented generation, usually shortened to RAG, answers questions
from a document collection instead of relying only on what a language model
memorised during training. The pipeline has two halves. Offline, documents are
loaded, split into chunks, and indexed. Online, a question is matched against
the index, the most relevant chunks are retrieved, and those passages ground
the answer. Grounding matters because a language model on its own can produce
fluent text that is simply wrong, a failure often called hallucination.
Retrieved passages give the answer a source that a reader can check.

Chunking is the unglamorous step that quietly decides quality. Chunks that are
too large dilute the relevant sentence inside unrelated text and waste the
context window. Chunks that are too small lose the surrounding explanation that
makes a fact meaningful. Overlapping chunks, where consecutive chunks share
some text, protect facts that straddle a boundary. Every chunk should keep its
source document and position, because that metadata is what makes citations
possible later: an answer can point to the exact passage it came from.

Retrieval itself can start simple. A TF-IDF index scores chunks by keyword
overlap with the question, weighted so rare informative words count more than
common ones, and ranks by cosine similarity. TF-IDF needs no model download
and no API key, and its behaviour is easy to inspect, which makes it a good
baseline. Its weakness is vocabulary mismatch: a question about "automobiles"
will not match a passage that only says "cars". Embedding models fix this by
mapping text to vectors where similar meanings sit close together, at the cost
of a model dependency and less transparent scoring. A common production design
combines both, then reranks the shortlist with a stronger model.

Evaluation separates a demo from a system. A labelled set of questions, each
with the document that should answer it, lets you measure recall at k, meaning
how often the right document appears in the top k retrieved chunks, and mean
reciprocal rank, which rewards putting the right chunk first. Citation hit
rate checks that the final answer actually cites the expected source. Just as
important is refusal behaviour: when nothing retrieved is relevant, the system
should say the evidence is insufficient rather than inventing an answer.
