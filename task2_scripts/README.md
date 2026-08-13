The pipeline is split into separate scripts because FAISS and Torch/Transformers caused local crashes (SIGSEGV exit code 139) when they were 
used in the same python process on macOS. Therefore, CLIP embedding and FAISS indexing/search are run as separate scripts.

- 02a does the OpenCV video step and the CLIP image embedding step. It detects clips with a simple histogram-based scene-change heuristic, 
samples frames from each clip, computes CLIP embeddings, averages the sampled frame embeddings and saves one embedding per clip.


- 02b builds the FAISS index from the saved clip embeddings.


- 02c encodes the text query with CLIP and saves the query embedding.


- 02d searches the FAISS index and prints the top clip results.
