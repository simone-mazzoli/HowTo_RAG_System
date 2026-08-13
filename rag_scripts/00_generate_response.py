import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.append(str(PROJECT_DIR)) #so we can import chat_loop_03.py

from chat_loop_03 import build_prompt, safe_generate

'''
This script runs the language model step in a separate process
'''


#paths
PATH_GENERATED = PROJECT_DIR / 'generated/rag'
PATH_INPUT = PATH_GENERATED / 'generation_input.json'
PATH_OUTPUT = PATH_GENERATED / 'generation_output.txt'


#load prompt parts
payload = json.loads(PATH_INPUT.read_text())

#build full prompt
prompt = build_prompt(
    payload['system_prompt'],
    payload['history'],
    context = payload.get('context', '')
)

#generate response
response = safe_generate(prompt)

#save response
PATH_OUTPUT.write_text(response)
print('response saved')
