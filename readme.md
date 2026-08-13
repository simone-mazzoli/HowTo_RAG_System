This project implements  Multimodal Retrieval-Augmented Generation system (RAG) for answering how-to questions through a database of WikiHow articles and videoclips.

Given a text user-query, the system retrieves semantically relevant articles via FAISS and SQL search. The titles and summaries of the articles are then injected as prompt to a small LLM to generate a step-bt-step answer (chat_loop_03.py). After that the system finds matching instructional video clips for each step through a CLIP-based retriever. 
The RAG_pipeline.py script ties everything together. Running that script executes a full query end-to-end.

Pipeline:

- 01_text_preprocessing.py builds the WikiHow database and text FAISS indices
- task2_scripts/02a_video_embeddings.py and task2_scripts/02b_build_clip_faiss.py build the clip embeddings and clip FAISS index
- article_retriever_04.py loads the WikiHow database and text indices for semantic retrieval
- video_retriever_05.py contains the CLIP-based video retriever class
- chat_loop_03.py contains the chatbot logic from assignment 9
- RAG_pipeline.py runs article retrieval, prompt construction, generation, and video retrieval


Limitations:

- Task 2 is split into separate scripts because faiss and Torch/Transformers caused local macOS SIGSEGV crashes when they were used in the same python process
- RAG_pipeline.py also uses small helper scripts in rag_scripts/ for the same reason
- the models used are all-MiniLM-L6-v2, openai/clip-vit-base-patch32, and TinyLlama/TinyLlama-1.1B-Chat-v1.0


Component interaction:

The user query first goes to the ArticleRetriever, which returns the most relevant WikiHow article titles and summaries. 
These retrieved text snippets are then inserted into the prompt context in chat_loop_03.py, where the LLM generates a step-by-step response. 
RAG_pipeline.py then splits the generated response into individual steps and uses them as CLIP text queries. These step queries are finally used to search the video clip FAISS index and return the top matching clips.

How to run:
First run 01_text_preprocessing.py to build the WikiHow database and text indices. Then run the Task 2 preprocessing scripts to build the clip embeddings and clip FAISS index. After that, RAG_pipeline.py can be run to execute the full retrieval-augmented generation pipeline from article retrieval to video clip retrieval.