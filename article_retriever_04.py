import sqlite3
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

#Task 1
'''
This module wraps the SQLite db with article metadata, and the two FAISS indices built over
title-only and title+summary embeddings.
'''

MODEL_NAME = 'all-MiniLM-L6-v2'


class ArticleRetriever:
    def __init__(self, db_path, idx_title_path, idx_summary_path, model_name= MODEL_NAME):
        '''
        loads the SQLite database connection, the two FAISS indices, and the
        sentence embedding model
        '''
        self.conn = sqlite3.connect(Path(db_path), check_same_thread=False)
        self.idx_title = faiss.read_index(str(idx_title_path))
        self.idx_summary = faiss.read_index(str(idx_summary_path))
        self.model = SentenceTransformer(model_name)

        rows = self.conn.execute('SELECT id FROM articles ORDER BY id').fetchall() 
        self.ids = [r[0] for r in rows] #ids list maps FAISS row position to article id

    #single-index search:
    def _search_index(self, query_embedding, index, k):
        '''
        searches a single FAISS index. 
        Returns list of (article_id, distance)
        '''
        distances, positions = index.search(query_embedding, k)
        results = []
        for dist, pos in zip(distances[0], positions[0]):
            if pos == -1: #skips empty slots
                continue
            results.append((self.ids[pos], float(dist)))
        return results

    @staticmethod
    def _dist_to_score(results):
        '''
        converts L2 distances to similarity scores in (0, 1]
        small distance = score close to 1
        '''

        return {article_id: 1.0 /(1.0 + dist) for article_id, dist in results}

    #semantic search (with both indices)
    def semantic_search(self, query, k=5, weight_title=0.5, weight_summary=0.5, candidate_k=15):
        '''
        encodes the query once, searches both the title-only and the
        title + summary indices, converts distances to scores, and weigths them
        returns the top-k article ids sorted by best score
        '''

        query_embedding = self.model.encode([query]).astype(np.float32)

        title_hits = self._search_index(query_embedding, self.idx_title, candidate_k)
        summary_hits = self._search_index(query_embedding, self.idx_summary, candidate_k)

        title_scores = self._dist_to_score(title_hits)
        summary_scores = self._dist_to_score(summary_hits)

        all_ids = set(title_scores) | set(summary_scores)
        combined = []
        for article_id in all_ids:
            score = (weight_title * title_scores.get(article_id, 0.0)
                     + weight_summary * summary_scores.get(article_id, 0.0))
            combined.append((article_id, score))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:k]

    #keyword fallback
    def keyword_search(self, query, k=5):
        '''
        fallback search over title and summary if semantic search does not work
        '''
        like_query = f'%{query}%'
        rows = self.conn.execute(
            'SELECT id, title, summary FROM articles '
            'WHERE title LIKE ? OR summary LIKE ? LIMIT ?',
            (like_query, like_query, k)
        ).fetchall()
        return [(r[0], 1.0) for r in rows] #fixed score

    #metadata lookup
    def get_metadata(self, article_id):
        '''
        fetches title and summary for a given article id from the database
        '''
        row = self.conn.execute(
            'SELECT title, summary FROM articles WHERE id = ?', (article_id,)
        ).fetchone()
        if row is None:
            return None
        return {'id': article_id, 'title': row[0], 'summary': row[1]}

    #top level retrieval (with fallback)
    def retrieve(self, query, k=5, weight_title=0.5, weight_summary=0.5,
                 score_threshold=0.05):
        '''
        runs semantic search, if it returns nothing or all scores below score_threshold:
        falls back to keyword search

        returns a list of dicts: {id, title, summary, score}.
        '''
        hits = self.semantic_search(query, k=k, weight_title=weight_title,
                                     weight_summary=weight_summary)

        used_fallback = False
        if not hits or all(score < score_threshold for _, score in hits):
            hits = self.keyword_search(query, k=k)
            used_fallback = True

        results = []
        for article_id, score in hits:
            meta = self.get_metadata(article_id)
            if meta is None:
                continue
            meta['score'] = score
            meta['fallback'] = used_fallback
            results.append(meta)
        return results

    #context formatting for RAG
    def format_context(self, results, max_chars=1000):
        '''
        formats retrieved articles into a single context string
        to place in build_prompt() context block. Trims to
        max_chars (separate budget from conversation history)
        '''
        snippets = []
        for r in results:
            snippet = f"Title: {r['title']}\nSummary: {r['summary']}"
            snippets.append(snippet)

        context = '\n---\n'.join(snippets)
        if len(context) > max_chars:
            context = context[:max_chars].rsplit('\n', 1)[0]
        return context


if __name__ == '__main__':
    #test
    PROJECT_DIR = Path(__file__).resolve().parent
    PATH_GENERATED = PROJECT_DIR / 'generated/text'

    retriever = ArticleRetriever(
        db_path=PATH_GENERATED / 'wikihow.db',
        idx_title_path=PATH_GENERATED / 'faiss_title.index',
        idx_summary_path=PATH_GENERATED / 'faiss_title_summary.index',
    )

    results = retriever.retrieve('how to paint a landscape', k=5)
    for r in results:
        print(f"[{r['id']}] {r['title']} (score={r['score']:.3f}, fallback={r['fallback']})")

    print('\n--- context block ---')
    print(retriever.format_context(results))
