import os

import Part_LLM
import Part_PDF
import Part_Embedding


def poser_question(qa_chain, question, question_prompt, afficher_sources=False):
    print(f"\nQuestion: \n<<{question}>>\n")

    result = qa_chain.invoke({"query": question_prompt}) # Partie qui génère la réponse / sélection le chunk et génère un réponse avec mon LLM en local !
    reponse = result['result']

    print(f"Réponse: \n{reponse}\n")

    if afficher_sources:
        print("Sources:")
        for i, doc in enumerate(result['source_documents'], 1):
            page = doc.metadata.get('page', 'N/A')
            extrait = doc.page_content[:150]
            print(f"   [{i}] Page {page}: {extrait}...\n")

    return reponse


def initialiser_rag(chemin_pdf, nom_modele="mistral"):
    print("Initialisation du RAG...\n")

    if not os.path.exists(chemin_pdf):
        print(f"Fichier introuvable: {chemin_pdf}")
        return None

    documents = Part_PDF.charger_pdf(chemin_pdf)
    chunks = Part_PDF.decouper_documents(documents)
    vectorstore = Part_Embedding.creer_base_vectorielle(chunks)
    qa_chain = Part_Embedding.creer_chaine_qa(vectorstore, nom_modele)

    print("\n✅ RAG prêt à l'emploi!\n")
    return qa_chain


def main():
    # A chnger si on veut mettre un autre PDF !!
    CHEMIN_PDF = "documents/cours_IA.pdf"
    DOCUMENT_PDF = "Un cours sur l'intelligence artificielle à travers son histoire et ses algorithmes"

    MODELE = Part_LLM.Model_LLM

    qa_chain = initialiser_rag(CHEMIN_PDF, MODELE)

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

        #
        #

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