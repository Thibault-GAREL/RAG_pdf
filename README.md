# 🤖📄Mini RAG pour l'intelligence lab

![Gif RAG](Video/Gif-video.gif)

## Mini RAG :  
Concevez un petit chatbot basé sur un **modèle RAG**. Vous utiliserez un jeu de documents simple, mono-source (PDF, site web, wiki personnel...) pour construire un pipeline minimal (embedding + vector search + modèle). Le but est d’afficher une réponse en langage naturel à une question posée. Vous pouvez utiliser LangChain ou tout autre outil équivalent.

🚨🚨🚨**Aller voir la video dans le dossier Video**🚨🚨🚨

Pour faire l'intéralité de ce projet (Code, Vidéo, compréhension,etc.) j'ai mis **1 jour** entier. 

---

### Code LLM :  
J'avais déjà fait la partie LLM qui est relier mon LLM ollama en local avec des requests !
Pour faire fonctionner cette partie, il faut :
- Avoir ollama avec un modèle installer qui marche. Moi, j'ai mis mistral 7B qui marche bien et parle bien français ! (On peut changer le modèle en mettant dans Part_LLM, Model_LLM = "...")
- Aller sur son CMD et faire "ollama run mistral"

---

### Code RAG :
J'ai utiliser la library LangChain que je ne connaissais pas du tout. Pour apprendre et faire le code, j'ai utilisé l'IA claude !

Pour changer le document, il faut changer CHEMIN_PDF et DOCUMENT_PDF !

Pour la partie avec la recherche de similarité pour donner les bons chunks au LLM, on procède comme ça :
Quand vous posez une question :
Votre question est aussi vectorisée
On calcule la similarité entre le vecteur de votre question et tous les vecteurs des chunks
On récupère les k chunks les plus similaires (typiquement k=3 à 5)

---

### PDF :
J'ai pris un PDF sur l'intelligence artificielle pour une petite mise en abime ! (Il y a des dates et des informations que le LLM simple n'a pas, par exemple, les étapes et dates de l'histoire de l'IA)  

De plus, j'ai pris un pdf test qui soit linéaire et pas complexe dans sa composition pour éviter de changement de colonne ou de mauvaise lecture

---

## Exemple d'Output

Input :
```bash
Peux tu me faire un résumé simple et rapide des étapes de l'histoire de l'IA avec les différents dates ?
```

Output sans le RAG :
```bash
 Bien sûr, voici une brève synthèse de l'histoire de l'Intelligence Artificielle (IA) en quelques étapes clés :

1. Les débuts :
   - Années 1950 : Le terme "Intelligence Artificielle" est créé par John McCarthy à l'Université de Dartmouth.
   - 1956 : Première conférence sur les machines intelligentes (Dartmouth Conference) qui établit le champ de
recherche de l'IA.

2. Années 1960 : L'exil de l'intelligence artificielle :
   - Après des promesses initiales, la conception et la réalisation d'IA dépassent les capacités des chercheurs,
ce qui mène à un scepticisme accru.

3. Années 1970 : Renaissance de l'intelligence artificielle :
   - L'informatique se développe et améliore les capacités de traitement des données, offrant de nouveaux défis à
l'IA.
   - 1972 : Le jeu d'échecs est gagné par un programme informatique (deux ans après le premier match perdant).
   - Années 1970-1980 : Développement des réseaux de neurones artificiels.

4. Années 1980 à aujourd'hui : Développement de l'IA appliquée et du Machine Learning (ML) :
   - 1986 : Le programme IBM Watson gagne le Jeu du Wheel of Fortune.
   - Années 1990-2000 : Boom de la recherche sur les algorithmes d'apprentissage automatique.
   - 2005 : Introduction de Deep Blue (programme d'échecs).
   - Années 2010-aujourd'hui : Naissance et développement des réseaux de neurones profonds (Deep Learning), qui
amènent des progrès importants dans les domaines tels que la vision artificielle, le traitement du langage naturel
et l'apprentissage automatique.
   - 2016 : AlphaGo bat le champion mondial du Go (un jeu très complexe).
   - Depuis quelques années, les avancées de l'IA commencent à s'appliquer à des domaines tels que la santé, la
finance et le marketing.
```

Output avec le RAG :
```bash
 Bien sûr, voici une synthèse simplifiée de l'histoire de l'intelligence artificielle :
1. La gestation de l'IA (1943-1955) : c'est la période où ont été menés les premiers travaux considérés comme les débuts de l'IA, même si le terme n'existait pas encore. Les travaux de McCulloch et Pitts sont notables dans cette époque en introduisant une conception de neurone artificiel en 1943.
2. Naissance de l'AI (1956) : Alan Turing a publié son article "Computing Machinery and Intelligence" en 1950, où il a posé la question de savoir si les machines pourraient déterminer s'il y avait des pensées dans une machine. En 1956, John McCarthy a inventé le terme "intelligence artificielle", et un groupe de recherche à Dartmouth est connu comme étant la naissance de l'AI moderne.
3. La période d'expansion (1960-1974) : Les progrès dans les ordinateurs ont permis aux chercheurs en AI de développer des systèmes plus complexes, notamment dans le domaine des langages naturels et des raisonnements logiques.
4. La période de l'introspection (1975-1980) : Les résultats de la recherche en AI ont été décevants pendant cette période. Les chercheurs ont commencé à se demander si les machines pourraient réalement penser ou ne pas penser de manière significativement différente des humains, et plusieurs ont proposé que la solution était d'imiter plus étroitement le cerveau humain.
5. La période du renouveau (1980-présent) : Depuis les années 1980, il y a eu un grand nombre de progrès dans l'AI. Les avancées dans les algorithmes d'apprentissage automatique, la reconnaissance des images et la perception artificielle ont permis aux machines de devenir capables de réaliser des tâches préalablement considérées comme impossibles pour les ordinateurs.
```

---

## Conclusion  

On peut voir que l'IA sans RAG dit des **fausses informations** : "- 2005 : Introduction de Deep Blue (programme d'échecs)." (C'est un petit LLM)

Si on se base sur l'output, on peut voir que le modèle se repose bien sur le document pdf sur l'IA :
- Les dates et les noms des étapes sont bien en partie les mêmes que le document comme "**La gestation de l'IA (1943-1955)**..." comme le document !

✅ Le RAG améliore donc la réponse au information !


## Problèmes  

J'ai différents problèmes qui me semble complexe à résoudre :  
- Lorsqu'on pose une question hors-sujet par rapport au pdf RAG, il va forcément tenter de répondre en se basant sur le document en prennant pour source :
```bash
Input : Bonjour !
Output :   Bonjour, chaque fois que vous indiquez des informations sous la forme "informations que φ mais elle ` a l’avantage d’être beaucoup plus lisible", ce qui signifie "informations sur φ mais celles-ci ont l'avantage d'être beaucoup plus lisibles". Les nombres 12 suivant sont peut-être les scores obtenus pour chacune de ces informations en termes de lisibilité.
```
J'ai essayer de régler ce problème en ajustant le prompt et ça semble être efficace !

- Le temps d'assimilation et de réponse sont très largement au dessus de la latence humaine (On attend environ 10s sur un bon PC) ==> On pourrait régler avec du scalling et de l'optimisation !

---

### Prérequits :
Il faut installer :
- langchain
- langchain-community
- pypdf
- chromadb
- sentence-transformers
- requests

Avoir ollama et mistral de fonctionnelle sur son PC et le lancer pendant l'exécution du code !

---

## Source et inspiration
J'ai utilisé Claude AI comme je l'ai dit précédament !

Sinon, j'ai fait le code moi-même.  

N'hésitez pas aller voir mes autres projets 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
