import faiss
import numpy as np
from pathlib import Path

'''
This script loads the saved clip embeddings and builds a FAISS index
'''


#paths
TASK2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TASK2_DIR.parent
PATH_GENERATED = PROJECT_DIR / 'generated/task2'
PATH_CLIP_EMBEDDINGS = PATH_GENERATED / 'clip_embeddings.npy'
PATH_CLIP_META = PATH_GENERATED / 'clip_meta.npy'
PATH_CLIP_INDEX = PATH_GENERATED / 'faiss_clips.index'


#load clip embeddings and metadata
all_embeddings = np.load(PATH_CLIP_EMBEDDINGS)
all_meta = np.load(PATH_CLIP_META, allow_pickle = True)

#build FAISS index
dim = all_embeddings.shape[1]
clip_index = faiss.IndexFlatL2(dim)
clip_index.add(all_embeddings.astype(np.float32))

#save index
faiss.write_index(clip_index, str(PATH_CLIP_INDEX))

print('built faiss index')
print('clip metadata rows:', len(all_meta))
print('vectors added:', clip_index.ntotal)
