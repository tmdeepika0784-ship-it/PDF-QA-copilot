"""Vector storage and similarity retrieval powered by ChromaDB and LangChain."""


def store_chunks(chunks: list[str], source_name: str) -> None:
    """Embed text chunks and persist them in ChromaDB."""
    raise NotImplementedError("Vector storage will be implemented in an upcoming milestone.")


def retrieve_relevant_chunks(query: str, top_k: int = 4) -> list[str]:
    """Retrieve the most relevant text chunks from ChromaDB for a user query."""
    raise NotImplementedError("Similarity retrieval will be implemented in an upcoming milestone.")
