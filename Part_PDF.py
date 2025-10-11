from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def charger_pdf(chemin_pdf):
    print("Chargement du PDF :")
    loader = PyPDFLoader(chemin_pdf)
    documents = loader.load()
    print(f"   => {len(documents)} pages chargées")
    return documents


def decouper_documents(documents):
    print("Découpage en morceaux...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   => {len(chunks)} morceaux créés")
    return chunks


