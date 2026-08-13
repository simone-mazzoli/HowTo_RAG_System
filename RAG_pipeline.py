import re
from pathlib import Path
import json
import subprocess

#regex to pull separated enumerated steps
STEP_PATTERN = re.compile(
    r'^\s*\*{0,2}(?:step\s*)?\d+[.\):]\*{0,2}\s+(.+)',
    re.MULTILINE | re.IGNORECASE
)

#sentence-level fallback
SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')

def split_into_steps(response):
    '''
    extract individual enumerated steps from the generated response.
    falls back to splitting every sentence.
    If that also fails, returns the whole response as a single step
    '''
    steps = STEP_PATTERN.findall(response)
    if steps:
        return [s.strip() for s in steps]
    
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(response) if s.strip()]
    if sentences:
        return sentences

    return [response.strip()] if response.strip() else []


class RAGPipeline:
    def __init__(self, article_retriever=None, video_retriever=None,
                 system_prompt=None, max_history_turns=10):
        '''
        puts together the article retriever, the chat loop, and the video retriever. 
        Keeps conversation history
        '''
        self.articles = article_retriever
        self.videos = video_retriever
        self.system_prompt = system_prompt or (
        "You are a helpful assistant that answers how-to questions. "
        "Answer with at most 10 steps. Always base your answers on the context provided.\n"
        "For each step, write ONLY one full sentence explaining why the step matters or how to do it well.\n\n"
        "correct example:\n"
        "1. First step. This matters because...\n"
        "2. Second step. This can be done by...\n"
        ".....\n"
        "10. Tenth step. This allows...\n"

        )
        self.history = []
        self.max_history_turns = max_history_turns
        self.project_dir = Path(__file__).resolve().parent
        self.path_generated = self.project_dir / 'generated/rag' #store temp rag files here
        self.path_generated.mkdir(parents=True, exist_ok=True)
        self.path_task2 = self.project_dir / 'task2_scripts'
        self.path_rag_scripts = self.project_dir / 'rag_scripts'

    def _run_script(self, script_path, *args):
        #run helper script as separate process
        subprocess.run(
            ['python3', str(script_path), *[str(arg) for arg in args]],
            check=True
        )

    #article retrieval + context
    def _retrieve_articles(self, query, k_articles):
        #encode text query first
        self._run_script(
            self.path_rag_scripts / '01_encode_article_query.py',
            query,
        )
        #then search the text indices
        self._run_script(
            self.path_rag_scripts / '02_search_article_faiss.py',
            query,
            k_articles
        )
        out_path = self.path_generated / 'article_results.json'
        payload = json.loads(out_path.read_text())
        return payload['articles'], payload['context']

    #generation
    def _generate(self, query, context):
        self.history.append({'role': 'user', 'content': query})
        if len(self.history) > self.max_history_turns:
            self.history = self.history[-self.max_history_turns:]

        input_path = self.path_generated / 'generation_input.json'
        output_path = self.path_generated / 'generation_output.txt'
        payload = {
            'system_prompt': self.system_prompt,
            'history': self.history,
            'context': context
        }
        #save prompt parts for the llm script
        input_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

        self._run_script(
            self.path_rag_scripts / '00_generate_response.py'
        )
        response = output_path.read_text().strip()

        self.history.append({'role': 'assistant', 'content': response})
        return response

    def _aggregate_video_hits(self, clip_hits, k_videos, clips_per_video):
        videos = {} #group clips by video id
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
        return ranked[:k_videos]

    #video retrieval by steps
    def _retrieve_videos(self, response, k_videos, clips_per_video):
        steps = split_into_steps(response)
        steps_path = self.path_generated / 'video_steps.json'
        out_path = self.path_generated / 'video_step_results.json'
        candidate_k = max(k_videos * clips_per_video, k_videos)

        #save generated steps for the clip query script
        steps_path.write_text(json.dumps(steps, indent=2, ensure_ascii=False))

        #encode all step queries with clip
        self._run_script(
            self.path_rag_scripts / '03_encode_video_queries.py'
        )
        #search clip faiss index
        self._run_script(
            self.path_rag_scripts / '04_search_video_faiss.py',
            candidate_k
        )

        raw_results = json.loads(out_path.read_text())
        step_results = []
        for item in raw_results:
            videos = self._aggregate_video_hits(item['clips'], k_videos, clips_per_video)
            step_results.append({'step': item['step'], 'videos': videos})
        return step_results

    #full pipeline run
    def run(self, query, k_articles=3, k_videos=3, clips_per_video=2):
        '''
        runs one full RAG: article retrieval - context injection - generation - step driven video retrieval. 
        returns a dict with scores, timestamps, and ids for each stage
        '''
        articles, context = self._retrieve_articles(query, k_articles)
        response = self._generate(query, context)
#        print(repr(response)) #debug
        step_video_results = self._retrieve_videos(response, k_videos, clips_per_video)

        return {
            'query': query,
            'retrieved_articles': [
                {
                    'id': a['id'],
                    'title': a['title'],
                    'summary': a['summary'],
                    'score': a['score'],
                    'fallback_used': a['fallback'],
                }
                for a in articles
            ],
            'context_used': context,
            'response': response,
            'video_results': step_video_results,
        }

    #text-only chat run
    def run_chat(self, query, k_articles=3):
        '''
        runs article retrieval + context injection + generation.
        used for the first chat ui version without video output
        '''
        articles, context = self._retrieve_articles(query, k_articles)
        response = self._generate(query, context)

        return {
            'query': query,
            'retrieved_articles': [
                {
                    'id': a['id'],
                    'title': a['title'],
                    'summary': a['summary'],
                    'score': a['score'],
                    'fallback_used': a['fallback'],
                }
                for a in articles
            ],
            'context_used': context,
            'response': response,
            'history': self.history,
        }

    def reset_history(self):
        '''Clears conversation history (e.g. when a UI starts a new chat).'''
        self.history = []


def print_result(result):
    '''
    prints a pipeline result to the console
    '''
    print(f"\nUser query: {result['query']}")

    print('\nRetrieved articles:')
    for a in result['retrieved_articles']:
        tag = ' [keyword fallback]' if a['fallback_used'] else ''
        print(f"  [{a['id']}] {a['title']} (score={a['score']:.3f}){tag}")

    print(f"\nAssistant response:\n{result['response']}")

    print('\nVideo clips per step:')
    for step_result in result['video_results']:
        print(f"  Step: {step_result['step']}")
        for v in step_result['videos']:
            print(f"    video={v['video_id']} score={v['score']:.3f}")
            for seg in v['segments']:
                print(f"      clip={seg['clip_id']} frames={seg['start']}-{seg['end']} "
                      f"score={seg['score']:.3f}")

#test
if __name__ == '__main__':
    pipeline = RAGPipeline()

    result = pipeline.run('how to become a mathematician')
    print_result(result)
