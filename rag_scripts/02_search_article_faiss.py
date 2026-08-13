import sqlite3
import numpy as np
import faiss
from pathlib import Path
import json
import sys

'''
This script loads the saved article query embedding and searches the two FAISS text indices
'''


#paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PATH_TEXT = PROJECT_DIR / 'generated/text'
PATH_RAG = PROJECT_DIR / 'generated/rag'
PATH_DB = PATH_TEXT / 'wikihow.db'
PATH_TITLE_INDEX = PATH_TEXT / 'faiss_title.index'
PATH_SUMMARY_INDEX = PATH_TEXT / 'faiss_title_summary.index'
PATH_QUERY_EMBEDDING = PATH_RAG / 'article_query_embedding.npy'
PATH_OUTPUT = PATH_RAG / 'article_results.json'


query = sys.argv[1] if len(sys.argv) > 1 else 'how to become a mathematician'
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def search_index(index, query_embedding, ids, k):
    #search one faiss index
    distances, positions = index.search(query_embedding, k)
    results = []
    for dist, pos in zip(distances[0], positions[0]):
        if pos == -1:
            continue
        results.append((ids[pos], float(dist)))
    return results


def dist_to_score(results):
    return {article_id: 1.0 / (1.0 + dist) for article_id, dist in results}


def keyword_search(conn, query, k):
    like_query = f'%{query}%'
    rows = conn.execute(
        'SELECT id, title, summary FROM articles '
        'WHERE title LIKE ? OR summary LIKE ? LIMIT ?',
        (like_query, like_query, k)
    ).fetchall()
    return [(r[0], 1.0) for r in rows]


def format_context(results, max_chars = 1000):
    #build context block for the llm
    snippets = []
    for r in results:
        snippet = f"Title: {r['title']}\nSummary: {r['summary']}"
        snippets.append(snippet)

    context = '\n---\n'.join(snippets)
    if len(context) > max_chars:
        context = context[:max_chars].rsplit('\n', 1)[0]
    return context


print('loading article search data')
conn = sqlite3.connect(PATH_DB)
idx_title = faiss.read_index(str(PATH_TITLE_INDEX))
idx_summary = faiss.read_index(str(PATH_SUMMARY_INDEX))
query_embedding = np.load(PATH_QUERY_EMBEDDING).astype(np.float32)

rows = conn.execute('SELECT id FROM articles ORDER BY id').fetchall()
ids = [r[0] for r in rows] #map faiss row to article id

#search both text indices
title_hits = search_index(idx_title, query_embedding, ids, 20)
summary_hits = search_index(idx_summary, query_embedding, ids, 20)

title_scores = dist_to_score(title_hits)
summary_scores = dist_to_score(summary_hits)

all_ids = set(title_scores) | set(summary_scores)
combined = []
for article_id in all_ids:
    score = 0.5 * title_scores.get(article_id, 0.0) + 0.5 * summary_scores.get(article_id, 0.0)
    combined.append((article_id, score))

combined.sort(key = lambda x: x[1], reverse = True)
hits = combined[:k]

used_fallback = False #switch to sql fallback if needed
if not hits or all(score < 0.05 for _, score in hits):
    hits = keyword_search(conn, query, k)
    used_fallback = True

results = []
for article_id, score in hits:
    row = conn.execute(
        'SELECT title, summary FROM articles WHERE id = ?',
        (article_id,)
    ).fetchone()

    if row is None:
        continue

    results.append({
        'id': article_id,
        'title': row[0],
        'summary': row[1],
        'score': score,
        'fallback': used_fallback
    })

payload = { #store retrieval results and context
    'query': query,
    'articles': results,
    'context': format_context(results)
}

PATH_OUTPUT.parent.mkdir(parents = True, exist_ok = True)
PATH_OUTPUT.write_text(json.dumps(payload, indent = 2, ensure_ascii = False))

print('article results saved')
