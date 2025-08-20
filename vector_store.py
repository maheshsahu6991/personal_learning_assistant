from langchain_community.vectorstores import FAISS

class VectorStore:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.store = None

    def build(self, documents):
        self.store = FAISS.from_documents(documents,self.embeddings)
        return self.store

    def retrieve(self, k=3):
        return self.store.as_retriever(search_kwargs={"k":k})