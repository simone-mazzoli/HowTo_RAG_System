import numpy as np
from pathlib import Path
import torch
import sys
from transformers import CLIPProcessor, CLIPModel

'''
This script encodes a text query with CLIP for testing
'''


#paths
TASK2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TASK2_DIR.parent
PATH_GENERATED = PROJECT_DIR / 'generated/task2'
PATH_QUERY_EMBEDDING = PATH_GENERATED / 'clip_query_embedding.npy'


#query for text-to-clip retrieval test
query = sys.argv[1] if len(sys.argv) > 1 else 'how to put shoes to a horse'


#load CLIP model
clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
clip_model.eval()

device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
clip_model.to(device)

print('CLIP model loaded')
print('device', device)


#tokenize into tensors
inputs = clip_processor(text=[query], return_tensors = 'pt')
inputs = {k: v.to(device) for k, v in inputs.items()}

#encode query with CLIP
with torch.no_grad():
    query_emb = clip_model.get_text_features(**inputs)

    #some transformer versions return an output object instead of a tensor
    if hasattr(query_emb, 'pooler_output'):
        query_emb = query_emb.pooler_output

    query_emb = query_emb / query_emb.norm(dim=-1, keepdim=True)

#save query embedding
np.save(PATH_QUERY_EMBEDDING, query_emb.detach().cpu().numpy().astype(np.float32))
print('clip query embedding saved')
