from langchain_community.embeddings import HuggingFaceEmbeddings

class EmbeddingGenerator:
    def __init__(self, model_name, api_key=None):
        self.model_name = model_name
        self.api_key = api_key
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=self.model_name
        )

    def embed_documents(self, docs):
        return [self.embedding_model.embed_query(doc.page_content) for doc in docs]
    
    def embed_query(self, query:str):
        return self.embedding_model.embed_query(query)