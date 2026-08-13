import subprocess
from pathlib import Path

'''
This script runs all Task 2 scripts in order. The scripts are called as separate processes because faiss and torch in the same process caused
crashed on macOS (SIGSEGV / exit code 139), so they had to be separated
'''


#paths
PROJECT_DIR = Path(__file__).resolve().parent
TASK2_DIR = PROJECT_DIR / 'task2_scripts'


scripts = [
    TASK2_DIR / '02a_video_embeddings.py',
    TASK2_DIR / '02b_build_clip_faiss.py',
    TASK2_DIR / '02c_encode_clip_query.py',
    TASK2_DIR / '02d_search_clip_faiss.py'
]


for script_path in scripts:
    print('running', script_path.name)
    subprocess.run(['python3', str(script_path)], check = True)

print('task 2 pipeline finished')
