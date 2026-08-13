
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re

'''
This script implements a chat loop using the TinyLlama model.
It builds prompts with system instructions, conversation history, and optional context for RAG.
response is validated before being returned to the user. The chat loop maintains history and manages context length
'''


if '__file__' in globals():
    PROJECT_DIR = Path(__file__).resolve().parent
else:
    PROJECT_DIR = Path.cwd()

#model setup:
MODEL_NAME = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'

#device
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device in ('cuda', 'mps') else torch.float32
)
model.to(device)
model.eval()

#prompt construction
def build_prompt(system_prompt, history, context=''):
    '''
    builds the prompt given system instructions, optional context block,
    and conversation history. context is atm empty, reserved for RAG.
    
    history is a list of dicts: [{'role': 'user', 'content'.....
    '''
    prompt = f'<|system|>\n{system_prompt}\n'
    
    if context: #optional
        prompt += f'<|context|>\n{context}\n'
    
    for turn in history:
        role = turn['role']
        content = turn['content']
        prompt += f'<|{role}|>\n{content}\n'
    
    prompt += '<|assistant|>\n'
    return prompt

# #testing
# system = 'You are a helpful assistant that answers how-to questions clearly and concisely.'
# history = [{'role': 'user', 'content': 'How do I paint a landscape?'}]
# print(build_prompt(system, history))




#chat loop:
def count_tokens(text):
    '''
    returns the number of tokens given a string
    '''
    return len(tokenizer.encode(text))

def truncate_history(history, max_tokens=512):
    '''
    removes oldest turns from history when total token count exceeds max_tokens.
    '''
    while True:
        full_text = ' '.join(turn['content'] for turn in history)
        if count_tokens(full_text) <= max_tokens or len(history) <= 1:
            break
        history.pop(0)
    return history


def generate_response(prompt, max_new_tokens=500):
    '''
    generates a response from the model given a prompt.
    stops on <EOS> token, role markers, or max_new_tokens.
    '''
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    
    #stop generation if any of these tokens appear
    stop_strings = ['<|user|>', '<|system|>', '<|context|>', tokenizer.eos_token]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            max_length=None,  #suppress warning
            do_sample=True,
            temperature=0.1,
            pad_token_id=tokenizer.eos_token_id,
            stop_strings=stop_strings,
            tokenizer=tokenizer
        )
    
    #extract only the newly generated tokens (avoids misalignment)
    response_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    response = tokenizer.decode(response_tokens, skip_special_tokens=False)
    
    #cut off at any stop string that leaked through
    for stop in stop_strings:
        if stop in response:
            response = response.split(stop)[0]
    
    return response.strip()


def chat_loop():
    '''
    main interactive chat loop. maintains conversation history,
    builds prompts, generates responses, and manages context length.
    '''
    system_prompt = (
    'You are a helpful assistant. Answer how-to questions ONLY as a short numbered list, '
    'one short step per line, like this:\n'
    '1. First step.\n2. Second step.\n3. Third step.\n'
    'Never write a paragraph. No intro, no commentary.'
    )
    history = []
    max_context_tokens = 512

    print('Chat started. Type "exit()" to quit.\n')

    while True:
        user_input = input('User: ')
        if user_input.lower() == 'exit()':
            break

        history.append({'role': 'user', 'content': user_input})
        history = truncate_history(history, max_context_tokens)

        prompt = build_prompt(system_prompt, history)
        response = safe_generate(prompt)

        print(f'Assistant: {response}\n')
        history.append({'role': 'assistant', 'content': response})




#Task 3
#output validation:
ROLE_TOKEN_PATTERN = re.compile(r'<\|(system|user|assistant|context)\|>')

def validate_response(response, min_chars=2, max_repeat_ratio=0.5):
    '''
    validates a generated response before showing it to the user.
    Returns (is_valid: bool, reason: str, cleaned_response: str)
    '''
    cleaned = response.strip()

    #empty/short response
    if len(cleaned) < min_chars:
        return False, 'empty_or_too_short', cleaned

    #special tokens leaked
    if ROLE_TOKEN_PATTERN.search(cleaned):
        cleaned = ROLE_TOKEN_PATTERN.split(cleaned)[0].strip()
        if len(cleaned) < min_chars:
            return False, 'leaked_role_token', cleaned

    #excessive repetition of a single token
    words = cleaned.split()
    if len(words) > 5:
        most_common_count = max(words.count(w) for w in set(words))
        if most_common_count / len(words) > max_repeat_ratio:
            return False, 'degenerate_repetition', cleaned

    #no latin alphabetic content
    if not re.search(r'[A-Za-z]', cleaned):
        return False, 'malformed_no_text', cleaned

    return True, 'ok', cleaned

#if the step after the limit appears remove all after
def enforce_step_cap(response, max_steps=10):
    stop_marker = f'{max_steps + 1}.'
    if stop_marker in response:
        response = response.split(stop_marker)[0]
    return response.strip()


def safe_generate(prompt, max_new_tokens=500, max_retries=1):
    '''
    Wraps generate_response with validation. Retries once on failure,
    then falls back to a graceful apology message.
    '''
    for attempt in range(max_retries + 1):
        raw = generate_response(prompt, max_new_tokens=max_new_tokens)
        is_valid, reason, cleaned = validate_response(raw)
        if is_valid:
            capped = enforce_step_cap(cleaned, max_steps=10)
            if capped.strip():
                return capped
        print(f'[validation retry: {reason}]')
    return 'Sorry, I could not generate a proper response to that. Could you rephrase your question?'



if __name__ == '__main__':
    chat_loop()


'''
Explain:
-How can we adapt this to inject retrieved how-to article text in the context block?

build_prompt() already has a context='' parameter inserted as a <|context|> block. 
A retrieval function would query a vector for the top-k relevant articles and pass their text concatenated

-how can we later include video metadata or caption?

we could add a small formatting function turning metadata into plain text and merging it to the context.
Regardless of the source the context block is just a string, so we can format and append any relevant information.

-how can we control how much retrieved content is passed to the model?

We could cap retrieved content with a separate token budget so that context is trimmed before its inserted to the build_prompt.
This budget should be distinct from the history token budget(max_context_tokens), so that retrieved content and conversation history dont directly compete for space
'''
