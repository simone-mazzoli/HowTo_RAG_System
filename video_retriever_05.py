import numpy as np
import faiss
import torch
from pathlib import Path
from transformers import CLIPModel, CLIPProcessor

#Task 2 CLIP-based video retrieval


CLIP_MODEL_NAME = 'openai/clip-vit-base-patch32'


class VideoRetriever:
    def __init__(self, index_path, meta_path, model_name=CLIP_MODEL_NAME, device=None):
        '''
        loads the FAISS clip index, the clip metadata array
        (video_id, clip_id, start, end) per row, and the CLIP model/processor
        used to encode text queries
        '''
        self.index = faiss.read_index(str(index_path))
        self.meta = np.load(meta_path, allow_pickle=True)

        self.device = device or torch.device(
            'mps' if torch.backends.mps.is_available()
            else 'cuda' if torch.cuda.is_available()
            else 'cpu'
        )

        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        self.model.to(self.device)

    #query encoding:
    def encode_query(self, query):
        '''
        encodes a free-text query with CLIP text encoder 
        and L2-normalizes that embedding
        '''
        inputs = self.processor( #CLIP has max tokens 77, if model fails to enumerate in steps the pipeline crashes if we do not truncate here
            text=[query],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=75,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            query_emb = self.model.get_text_features(**inputs)
            if hasattr(query_emb, 'pooler_output'):
                query_emb = query_emb.pooler_output
            query_emb = query_emb / query_emb.norm(dim=-1, keepdim=True)
        return query_emb.detach().cpu().numpy().astype(np.float32)

    #k-search
    def search(self, query, k=5):
        '''
        encodes the query, searches the FAISS clip index, and maps results
        back to (video_id, clip_id, start, end) via clip_meta.npy

        returns a list of dicts sorted by similarity
        '''
        query_emb = self.encode_query(query)
        k = min(k, self.index.ntotal)
        distances, positions = self.index.search(query_emb, k)

        results = []
        for dist, pos in zip(distances[0], positions[0]):
            if pos == -1:
                continue
            video_id, clip_id, start, end = self.meta[pos]
            similarity = 1.0 - float(dist) / 2.0  # see module docstring
            results.append({
                'video_id': video_id,
                'clip_id': clip_id,
                'start': start,
                'end': end,
                'score': similarity,
            })

        results.sort(key=lambda r: r['score'], reverse=True)
        return results

    #aggregate clips up to video level
    def search_videos(self, query, k=5, clips_per_video=3):
        '''
        aggregates clip-level hits by video_id,
        keeping each video best score and its top matching segments
        '''
        #pull a larger clip candidate pool
        clip_hits = self.search(query, k=max(k * clips_per_video, k))

        videos = {}
        for hit in clip_hits:
            vid = hit['video_id']
            videos.setdefault(vid, {'video_id': vid, 'score': hit['score'], 'segments': []})
            if hit['score'] > videos[vid]['score']:
                videos[vid]['score'] = hit['score']
            if len(videos[vid]['segments']) < clips_per_video:
                videos[vid]['segments'].append({
                    'clip_id': hit['clip_id'],
                    'start': hit['start'],
                    'end': hit['end'],
                    'score': hit['score'],
                })

        ranked = sorted(videos.values(), key=lambda v: v['score'], reverse=True)
        return ranked[:k]

#test:
if __name__ == '__main__':

    TASK2_DIR = Path(__file__).resolve().parent
    PROJECT_DIR = Path(__file__).resolve().parent
    PATH_GENERATED = PROJECT_DIR / 'generated/task2'

    retriever = VideoRetriever(
        index_path=PATH_GENERATED / 'faiss_clips.index',
        meta_path=PATH_GENERATED / 'clip_meta.npy',
    )

    print('--- clip-level results ---')
    for r in retriever.search('how to put shoes to a horse', k=5):
        print(f"video={r['video_id']}, clip={r['clip_id']}, "
              f"frames={r['start']}-{r['end']}, score={r['score']:.3f}")

    print('\n--- video-level aggregated results ---')
    for v in retriever.search_videos('how to put shoes to a horse', k=3):
        print(f"video={v['video_id']}, best_score={v['score']:.3f}, "
              f"segments={v['segments']}")
