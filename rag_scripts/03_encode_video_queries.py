import json
import numpy as np
from pathlib import Path
import torch
from transformers import CLIPProcessor, CLIPModel

'''
This script encodes all generated steps with CLIP in one process
'''


#paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PATH_RAG = PROJECT_DIR / 'generated/rag'
PATH_STEPS = PATH_RAG / 'video_steps.json'
PATH_QUERY_EMBEDDINGS = PATH_RAG / 'video_query_embeddings.npy'


steps = json.loads(PATH_STEPS.read_text())

#load clip text encoder
print('loading clip model')
clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
clip_model.eval()

device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
clip_model.to(device)
print('device', device)


all_embeddings = [] #one embedding per generated step

for step_text in steps:
    #encode one step with clip text encoder
    inputs = clip_processor(
        text=[step_text],
        return_tensors = 'pt',
        padding = True,
        truncation = True,
        max_length = 75,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        query_emb = clip_model.get_text_features(**inputs)

        if hasattr(query_emb, 'pooler_output'):
            query_emb = query_emb.pooler_output

        query_emb = query_emb / query_emb.norm(dim = -1, keepdim = True)

    all_embeddings.append(query_emb.detach().cpu().numpy().astype(np.float32)[0]) #store step emb


np.save(PATH_QUERY_EMBEDDINGS, np.array(all_embeddings, dtype = np.float32))
print('video query embeddings saved')
