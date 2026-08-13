import faiss
import numpy as np
from pathlib import Path
import json
import sys

'''
Using the saved CLIP text query we search the FAISS clip index. This is the text-to-clip retrieval test for the video preprocessing task
'''


#paths
TASK2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TASK2_DIR.parent
PATH_GENERATED = PROJECT_DIR / 'generated/task2'
PATH_CLIP_INDEX = PATH_GENERATED / 'faiss_clips.index'
PATH_QUERY_EMBEDDING = PATH_GENERATED / 'clip_query_embedding.npy'
PATH_CLIP_META = PATH_GENERATED / 'clip_meta.npy'


#load FAISS index, query embedding and metadata
clip_index = faiss.read_index(str(PATH_CLIP_INDEX))
query_emb = np.load(PATH_QUERY_EMBEDDING).astype(np.float32)
clip_meta = np.load(PATH_CLIP_META, allow_pickle = True)

#search nearest clips
k = int(sys.argv[1]) if len(sys.argv) > 1 else min(5, len(clip_meta))
k = min(k, len(clip_meta))
distances, positions = clip_index.search(query_emb, k)

results = []
for dist, pos in zip(distances[0], positions[0]):
    video_id, clip_id, start, end = clip_meta[pos]
    score = 1.0 - float(dist) / 2.0
    results.append({
        'video_id': video_id,
        'clip_id': clip_id,
        'start': int(start),
        'end': int(end),
        'distance': float(dist),
        'score': score
    })

#print results
print('TOP CLIP RESULTS:')
for item in results:
    print(f"video={item['video_id']}, clip={item['clip_id']}, "
          f"frames={item['start']}-{item['end']}, distance={item['distance']:.3f}")

if len(sys.argv) > 2:
    out_path = Path(sys.argv[2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print('clip results saved')
