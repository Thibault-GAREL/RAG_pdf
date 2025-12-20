from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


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


def creer_chaine_qa(vectorstore, nom_modele="Qwen2.5-Coder-32B-Instruct"):
    print(f"Création de la chaîne QA avec {nom_modele}...")
    llm = OVH_LLM()
    llm.model = nom_modele

    # Créer le retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Template de prompt pour le RAG
    template = """Utilise les informations de contexte suivantes pour répondre à la question.
Si tu ne trouves pas la réponse dans le contexte, dis-le clairement.

Contexte: {context}

Question: {query}

Réponse:"""

    prompt = PromptTemplate(
        input_variables=["context", "query"],
        template=template
    )

    # Fonction pour formater les documents
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Créer la chaîne RAG avec LCEL
    rag_chain = (
            {
                "context": retriever | format_docs,
                "query": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
    )

    # Wrapper pour retourner le format attendu (avec source_documents)
    class RAGChainWrapper:
        def __init__(self, chain, retriever):
            self.chain = chain
            self.retriever = retriever

        def invoke(self, inputs):
            query = inputs.get("query", "")
            # Récupérer les documents sources
            source_docs = self.retriever.invoke(query)
            # Obtenir la réponse
            result = self.chain.invoke(query)

            return {
                "result": result,
                "source_documents": source_docs
            }

    qa_chain = RAGChainWrapper(rag_chain, retriever)

    print("   => Chaîne QA prête")
    return qa_chain


import os
from openai import OpenAI
from langchain_core.language_models.llms import LLM
from typing import Optional, List

Model_LLM = "Qwen2.5-Coder-32B-Instruct"


class OVH_LLM(LLM):
    model: str = Model_LLM
    base_url: str = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
    temperature: float = 0
    max_tokens: int = 1024

    api_key = os.getenv("OVH_AI_ENDPOINTS_ACCESS_TOKEN")

    base_url: str = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"

    client = OpenAI(
        base_url=base_url,
        api_key=api_key
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Récupérer la clé API depuis la variable d'environnement
        api_key = os.getenv("OVH_AI_ENDPOINTS_ACCESS_TOKEN")

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key
        )

    @property
    def _llm_type(self) -> str:
        return "ovh_openai"

    def _call(
            self,
            prompt: str,
            stop: Optional[List[str]] = None,
            **kwargs
    ) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Erreur lors de l'appel à l'API: {str(e)}"


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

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


import os


def poser_question(qa_chain, question, question_prompt, afficher_sources=False):
    print(f"\nQuestion: \n<<{question}>>\n")

    result = qa_chain.invoke({"query": question_prompt})
    reponse = result['result']

    print(f"Réponse: \n{reponse}\n")

    if afficher_sources:
        print("Sources:")
        for i, doc in enumerate(result['source_documents'], 1):
            page = doc.metadata.get('page', 'N/A')
            extrait = doc.page_content[:150]
            print(f"   [{i}] Page {page}: {extrait}...\n")

    return reponse


def initialiser_rag(chemin_pdf, nom_modele="Qwen2.5-Coder-32B-Instruct"):
    print("Initialisation du RAG...\n")

    if not os.path.exists(chemin_pdf):
        print(f"Fichier introuvable: {chemin_pdf}")
        return None

    documents = charger_pdf(chemin_pdf)
    chunks = decouper_documents(documents)
    vectorstore = creer_base_vectorielle(chunks)
    qa_chain = creer_chaine_qa(vectorstore, nom_modele)

    print("\n✅ RAG prêt à l'emploi!\n")
    return qa_chain


def main():
    # A changer si on veut mettre un autre PDF !!
    CHEMIN_PDF = "DocumentRAG/Brutforce ssh - Authentication - OWASP Cheat Sheet Series.pdf"
    DOCUMENT_PDF = "Un document anti-seche pour régler les problèmes de Brutforce ssh"

    MODELE = Model_LLM

    try:
        qa_chain = initialiser_rag(CHEMIN_PDF, MODELE)
    except ValueError as e:
        print(f"\n{e}")
        return

    if not qa_chain:
        return

    print("=" * 60)
    print("🤖 Mini RAG Chatbot - Tapez '/bye' pour quitter")
    print("=" * 60)

    while True:
        question = input("\nVous (tapez votre question): ").strip()
        context = "Le document donnée est un document sur : " + DOCUMENT_PDF

        prompt = """Réponds en français de façon simple et structuré à cette question !
        Utilise les informations de contexte suivantes pour répondre à la question.
        Si la question n'est pas en rapport avec le contexte fourni, réponds UNIQUEMENT en te basant sur tes connaissances.

        Question: {""" + question + """}
        Contexte: {""" + context + """}

        Réponse à la question :
        """

        question_prompt = question + prompt

        if question.lower() in ['/bye', 'quit', 'exit', 'q']:
            print("\n👋 Au revoir!")
            break

        if not question:
            continue

        try:
            poser_question(qa_chain, question, question_prompt, afficher_sources=False)
            print("-" * 60)
        except Exception as e:
            print(f"Erreur: {e}")


if __name__ == "__main__":
    main()
#
# import os
#
# from openai import OpenAI
#
# # You can use the model dedicated URL
# url = "https://qwen-3-coder-30b-a3b-instruct.endpoints.kepler.ai.cloud.ovh.net/api/openai_compat/v1"
# # Or our unified endpoint for easy model switching with optimal OpenAI compatibility
# url = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
#
# client = OpenAI(
#     base_url=url,
#     api_key='eyJhbGciOiJFZERTQSIsImtpZCI6IjgzMkFGNUE5ODg3MzFCMDNGM0EzMTRFMDJFRUJFRjBGNDE5MUY0Q0YiLCJraW5kIjoicGF0IiwidHlwIjoiSldUIn0.eyJ0b2tlbiI6Im5MSmVJWjE2UDNvR2VDMGlDV0poYWlPVGZSRXkySHkwakhndDRzSFJZV0k9In0.RC9fuljhQvFa9j06wg17yhSCast9TYjhhVbUVWgDDHNpCKGo0rg5KbleAuLsPIRfMYliZgZU3ooeeJBRCICnDQ'
# )
#
# def chat_completion(new_message: str) -> str:
#     history_openai_format = [{"role": "user", "content": new_message}]
#
#     return client.chat.completions.create(
#         model="Qwen3-Coder-30B-A3B-Instruct",
#         messages=history_openai_format,
#         temperature=0,
#         max_tokens=1024
#     ).choices.pop().message.content
#
# print(chat_completion("Explain gravity for a 6 years old"))