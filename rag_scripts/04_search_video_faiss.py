import faiss
import numpy as np
from pathlib import Path
import json
import sys

'''
This script loads the saved CLIP step embeddings and searches the clip FAISS index
'''


#paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PATH_RAG = PROJECT_DIR / 'generated/rag'
PATH_TASK2 = PROJECT_DIR / 'generated/task2'
PATH_STEPS = PATH_RAG / 'video_steps.json'
PATH_QUERY_EMBEDDINGS = PATH_RAG / 'video_query_embeddings.npy'
PATH_CLIP_INDEX = PATH_TASK2 / 'faiss_clips.index'
PATH_CLIP_META = PATH_TASK2 / 'clip_meta.npy'
PATH_OUTPUT = PATH_RAG / 'video_step_results.json'


k = int(sys.argv[1]) if len(sys.argv) > 1 else 6

steps = json.loads(PATH_STEPS.read_text())
query_embeddings = np.load(PATH_QUERY_EMBEDDINGS).astype(np.float32)
clip_index = faiss.read_index(str(PATH_CLIP_INDEX))
clip_meta = np.load(PATH_CLIP_META, allow_pickle = True)


all_results = [] #store clip hits for each step

for step_text, query_emb in zip(steps, query_embeddings):
    step_query = query_emb.reshape(1, -1)
    step_k = min(k, len(clip_meta))
    #search clip index for this step
    distances, positions = clip_index.search(step_query, step_k)

    clip_hits = []
    for dist, pos in zip(distances[0], positions[0]):
        if pos == -1:
            continue

        video_id, clip_id, start, end = clip_meta[pos]
        score = 1.0 - float(dist) / 2.0
        clip_hits.append({
            'video_id': video_id,
            'clip_id': clip_id,
            'start': int(start),
            'end': int(end),
            'distance': float(dist),
            'score': score
        })

    all_results.append({
        'step': step_text,
        'clips': clip_hits
    })


PATH_OUTPUT.write_text(json.dumps(all_results, indent = 2))
print('video step results saved')
