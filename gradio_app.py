import cv2
import gradio as gr
from RAG_pipeline import RAGPipeline

'''
This script builds a simple gradio chat ui for the rag system
'''

pipeline = RAGPipeline()

ROOT_DIR = pipeline.project_dir.parent
PATH_VIDEOS = ROOT_DIR / 'data/howto100m_bundle/videos'

FPS = 30.0

_fps_cache = {}

def video_id_to_path(video_id):
    return str(PATH_VIDEOS / f'{video_id}.mp4')

def frame_to_seconds(video_id, frame):
    return frame / FPS

def count_tokens_approx(history, context=''):
    parts = [turn['content'] for turn in history]
    if context:
        parts.append(context)
    return len(' '.join(parts).split())


def flatten_video_results(video_results):
    rows = []
    for step_result in video_results:
        step_text = step_result['step']
        videos = step_result['videos']
        if not videos:
            continue

        best_video = max(videos, key=lambda v: v['score'])
        best_segment = max(best_video['segments'], key=lambda seg: seg['score'])

        video_id = best_video['video_id']
        rows.append({
            'title': step_text[:100],
            'video_id': video_id,
            'video_path': video_id_to_path(video_id),
            'timestamp': frame_to_seconds(video_id, best_segment['start']),
            'score': best_segment['score'],
        })

    return rows


def playlist_to_rows(playlist):
    return [
        [i + 1, item['title'], round(item['timestamp'], 2), round(item['score'], 3)]
        for i, item in enumerate(playlist)
    ]


def chat_turn(message, history_state, context_text, playlist_state):
    if not message.strip():
        token_text = f'approx token usage: {count_tokens_approx(history_state, context_text)}'
        return (
            history_state, history_state, context_text, token_text, '',
            playlist_state, playlist_to_rows(playlist_state)
        )

    pipeline.history = list(history_state)
    result = pipeline.run(message)

    history_state = pipeline.history
    context_text = result['context_used']
    playlist_state = flatten_video_results(result['video_results'])
    token_text = f'approx token usage: {count_tokens_approx(history_state, context_text)}'

    return (
        history_state, history_state, context_text, token_text, '',
        playlist_state, playlist_to_rows(playlist_state)
    )


def on_playlist_select(evt: gr.SelectData, playlist_state):
    row_index = evt.index[0]
    item = playlist_state[row_index]
    return f"{item['video_path']}#t={item['timestamp']}"


with gr.Blocks() as demo:
    gr.Markdown('# RAG Chat')

    system_prompt = gr.Textbox(
        label='Active system prompt', value=pipeline.system_prompt,
        lines=1, interactive=False
    )
    context_box = gr.Textbox(
        label='Current context', value='', lines=5, interactive=False
    )
    token_box = gr.Textbox(
        label='Token usage', value='approx token usage: 0', interactive=False
    )

    chatbot = gr.Chatbot(label='Chat',  height=400)

    history_state = gr.State([])
    playlist_state = gr.State([])

    with gr.Row():
        user_input = gr.Textbox(label='Your message', placeholder='Ask a how-to question...')
        send_button = gr.Button('Send')

    gr.Markdown(
        '## Video exploration\n'
        'Ranked video segments retrieved per generated step. Click a row to '
        'jump to that moment.'
    )

    with gr.Row():
        video_player = gr.Video(label='Video player', autoplay=True)
        playlist_table = gr.Dataframe(
            headers=['Rank', 'Title', 'Timestamp (s)', 'Score'],
            datatype=['number', 'str', 'number', 'number'],
            label='Ranked video segments',
            interactive=False,
            wrap=True,
            column_widths=['8%', '62%', '15%', '15%']
        )

    outputs = [chatbot, history_state, context_box, token_box, user_input,
               playlist_state, playlist_table]

    send_button.click(chat_turn,
        inputs=[user_input, history_state, context_box, playlist_state],
        outputs=outputs)
    user_input.submit(chat_turn,
        inputs=[user_input, history_state, context_box, playlist_state],
        outputs=outputs)

    playlist_table.select(on_playlist_select,
        inputs=[playlist_state], outputs=[video_player])



if __name__ == '__main__':
    demo.launch(allowed_paths=[str(PATH_VIDEOS)])
