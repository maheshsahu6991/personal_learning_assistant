from langchain_community.document_loaders import PyPDFLoader,TextLoader
from pathlib import Path

class DocumentLoader:
    def __init__(self,file_path:str):
        self.file_path = Path(file_path)

    def load(self):
        if self.file_path.suffix.lower() == '.pdf':
            loader = PyPDFLoader(str(self.file_path))
            return loader.load()
        elif self.file_path.suffix.lower() == '.txt':
            loader = TextLoader(str(self.file_path))
            return loader.load()
        else:
            raise ValueError(f'file format not supported of type {self.file_path}')
