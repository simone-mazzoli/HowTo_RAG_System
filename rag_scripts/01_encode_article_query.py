import numpy as np
from pathlib import Path
import sys
from sentence_transformers import SentenceTransformer

'''
This script encodes the article query separately because sentence-transformers and faiss caused local crashes together on macOS
'''


#paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PATH_GENERATED = PROJECT_DIR / 'generated/rag'
PATH_QUERY_EMBEDDING = PATH_GENERATED / 'article_query_embedding.npy'


query = sys.argv[1] if len(sys.argv) > 1 else 'how to become a mathematician'

PATH_GENERATED.mkdir(parents = True, exist_ok = True)

#load text model
print('loading article encoder')
model = SentenceTransformer('all-MiniLM-L6-v2')

#encode query
query_emb = model.encode([query]).astype(np.float32)
np.save(PATH_QUERY_EMBEDDING, query_emb)

print('article query embedding saved')
