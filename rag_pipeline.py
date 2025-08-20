from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_openai import ChatOpenAI

class RAGPipeline:
    def __init__(self,base_url, vector_store, api_key, model="gpt-4o-mini"):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(base_url=base_url,model=model, temperature=0, api_key=api_key)

    def get_answer(self, query,k=3):
        retriever = self.vector_store.retrieve(k)
        qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            chain_type="stuff"
        )
        return qa.run(query)
