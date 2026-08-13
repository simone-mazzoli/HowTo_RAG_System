import cv2
import pandas as pd
import numpy as np
from pathlib import Path
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

'''
This script creates clips from the howto videos and computes CLIP embeddings.
FAISS indexing is done in a separate script because faiss and torch caused crashes together on mac.
'''


#paths
TASK2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TASK2_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

PATH_VIDEOS = ROOT_DIR / 'data/howto100m_bundle/videos'
PATH_AVAILABLE = ROOT_DIR / 'data/howto100m_bundle/available_videos.csv'
PATH_TASK_IDS = ROOT_DIR / 'data/howto100m_bundle/task_ids.csv'
PATH_GENERATED = PROJECT_DIR / 'generated/task2'
PATH_CLIP_EMBEDDINGS = PATH_GENERATED / 'clip_embeddings.npy'
PATH_CLIP_META = PATH_GENERATED / 'clip_meta.npy'


#temporary small-batch settings
MAX_VIDEOS = None #set to None for all videos
MAX_CLIPS_PER_VIDEO = None #set to None for all clips
N_SAMPLES = 3 #number of frames sampled from each clip


#load metadata to check that dataset files are available
df_available = pd.read_csv(PATH_AVAILABLE)
df_tasks = pd.read_csv(PATH_TASK_IDS, sep='\t')
print('metadata loaded')


#clip generation strategy (scene-change heuristcs, 'histogram differences', grayscaled)
def extract_clips_histogram(video_path, threshold = 0.35, min_clip_frames = 15):
    '''
    detect scene changes by comparing changes in histograms of the frames.
    if difference exceeds threshold it is a scene change.
    returns list of tuples (start_frame, end_frame).
    '''
    cap = cv2.VideoCapture(str(video_path)) #open video
    clips = [] #list of tuples

    prev_hist = None #store previous frame hist
    clip_start = 0 #store current start clip frame
    frame_idx = 0 #tracks current frame number

    while True:
        ret, frame = cap.read() #ret is true or false (True if reading suceeded)
        if not ret: #break if no more frames
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #convert to grayscale
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]) #computes hist | hist size = 256, ranges from 0 to 256 | 0 is the channel | None mask
        hist = cv2.normalize(hist, hist).flatten() #normalize and flatten

        if prev_hist is not None: #skip comparison for first frame
            diff = cv2.compareHist(
                prev_hist,
                hist,
                cv2.HISTCMP_BHATTACHARYYA #distance type (0 identical, 1 opposite)
            )

            if diff > threshold:
                if frame_idx - clip_start >= min_clip_frames: #if clip is long enough
                    clips.append((clip_start, frame_idx - 1)) #save clip
                clip_start = frame_idx

        prev_hist = hist
        frame_idx += 1

    if frame_idx - clip_start >= min_clip_frames: #only happens for last clip
        clips.append((clip_start, frame_idx - 1)) #add

    cap.release() #close video and free resources
    return clips


#extract embeddings for each clip with clip-vit-b-32
print('loading CLIP model...')
clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
clip_model.eval()

device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
clip_model.to(device)
print('device:', device)


def get_clip_embedding(video_path, clip_start, clip_end, n_samples = 3):
    '''
    takes three frames for each clip and returns embedding as an average
    '''
    cap = cv2.VideoCapture(str(video_path))
    frame_indices = np.linspace(clip_start, clip_end, n_samples, dtype = int) #takes the sampled frames

    embeddings = []

    for idx in frame_indices: #loop over selected frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)) #jump to next frame_indices
        ret, frame = cap.read()

        if not ret: #if reading fails skip
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #opencv uses BGR so convert to RGB
        rgb = np.ascontiguousarray(rgb)
        img = Image.fromarray(rgb.copy()).convert('RGB')

        inputs = clip_processor(images = img, return_tensors = 'pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            emb = clip_model.get_image_features(**inputs)

            #some transformer versions return an output object instead of a tensor
            if hasattr(emb, 'pooler_output'):
                emb = emb.pooler_output

            emb = emb / emb.norm(dim=-1, keepdim=True)

        embeddings.append(emb.squeeze().detach().cpu().numpy())

    cap.release() #close video
    return np.mean(embeddings, axis = 0) if embeddings else None #return average | one vector per clip


#list all video files to process and checks output folder
video_files = list(PATH_VIDEOS.glob('*.mp4'))
if MAX_VIDEOS is not None:
    video_files = video_files[:MAX_VIDEOS]

PATH_GENERATED.mkdir(parents = True, exist_ok = True)

all_embeddings = []
all_meta = [] #(video_id, clip_id, clip_start, clip_end) for each embedding

#loop over all videos and extract embeddings for each clip
for video_number, video_path in enumerate(video_files, start = 1):
    '''
    for each video, split into clips, 
    compute CLIP embeddings for each clip,
    normalize the vectors, and store them along with metadata (video_id, clip_id, clip_start, clip_end)
    '''
    print('starting video', video_number, '|', video_path.name)

    clips = extract_clips_histogram(video_path)
    print('video', video_path.name, '| clips found', len(clips))

    if MAX_CLIPS_PER_VIDEO is not None:
        clips = clips[:MAX_CLIPS_PER_VIDEO]

    for clip_number, (clip_start, clip_end) in enumerate(clips, start = 1):
        clip_id = f'{video_path.stem}_clip_{clip_number:03d}'
        print('starting clip', clip_number, '| frames', clip_start, '-', clip_end)

        emb = get_clip_embedding(video_path, clip_start, clip_end, N_SAMPLES)

        if emb is not None:
            emb = emb / np.linalg.norm(emb)

            all_embeddings.append(emb)
            all_meta.append((
                video_path.stem,
                clip_id,
                int(clip_start),
                int(clip_end)
            ))


#save embeddings and metadata to disk
all_embeddings = np.array(all_embeddings).astype(np.float32)
np.save(PATH_CLIP_EMBEDDINGS, all_embeddings)
np.save(PATH_CLIP_META, np.array(all_meta, dtype = object))

print('clip embeddings created:', len(all_embeddings))
print('clip embeddings saved')
