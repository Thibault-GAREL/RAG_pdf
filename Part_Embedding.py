from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.llms.base import LLM



import Part_LLM

def creer_base_vectorielle(chunks):
    print("Création de la base vectorielle...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./vector_store"
    )
    print("   => Base vectorielle créée")
    return vectorstore


def creer_chaine_qa(vectorstore, nom_modele="mistral"):
    print(f"Création de la chaîne QA avec {nom_modele}...")
    llm = Part_LLM.OllamaLLM()
    llm.model = nom_modele
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    print("   => Chaîne QA prête")
    return qa_chain
