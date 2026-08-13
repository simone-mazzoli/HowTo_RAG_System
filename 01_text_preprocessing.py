import sqlite3
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

'''
In this script a SQLite DB is created, named 'articles' (id, title, summary, text). 
The DB is then filled with the wikihow-cleaned.csv file.
Embeddings are computed (bopth title only and title + summary) and stored in FAISS indices.
Finally a retrieve function is defined to query the indices and return the top k results.
Everything produces goes in the generated/text folder.
'''


#paths
PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
PATH_GENERATED = PROJECT_DIR / 'generated/text' 

PATH_DATA = ROOT_DIR / 'data/wikihow-cleaned/wikihow-cleaned.csv'
PATH_DATABASE = PATH_GENERATED / 'wikihow.db'
PATH_IDX_TITLE = PATH_GENERATED / 'faiss_title.index'
PATH_IDX_SUMMARY = PATH_GENERATED / 'faiss_title_summary.index'



#model
MODEL_NAME = 'all-MiniLM-L6-v2'

PATH_GENERATED.mkdir(parents = True, exist_ok = True)


#articles database set up
conn = sqlite3.connect(PATH_DATABASE)
conn.execute('''
    CREATE TABLE IF NOT EXISTS articles (
        id      INTEGER PRIMARY KEY AUTOINCREMENT,
        title   TEXT NOT NULL,
        summary TEXT,
        text    TEXT
        )
    ''')
conn.commit()
print('database ready')


#load csv and check column names
df_wikihow = pd.read_csv(PATH_DATA) #nrows=300 is a temporary small-batch testing setting, remove or change it for the full dataset
print('df_wikihow column names:',df_wikihow.columns)

#reset table during development to avoid duplicate rows
conn.execute("DELETE FROM articles")
conn.commit()

#insert wikihow data in the database
for _, row in df_wikihow.iterrows():
    conn.execute(
        'INSERT INTO articles (title, summary, text) VALUES (?,?,?)',
        (row['title'], row['summary'], row['text'])
    )
conn.commit()
print('wikihow data inserted into articles database, nrows', len(df_wikihow))


#load model for embeddings
model = SentenceTransformer(MODEL_NAME)

#fetch articles from the database (order by id)
rows = conn.execute('SELECT id, title, summary FROM articles ORDER BY id').fetchall() #returns list of tuples

#extract tuples to lists (needed for model.encode())
ids = [r[0] for r in rows] #r[0] is a tuple
titles = [r[1] for r in rows]
summaries = [r[2] if r[2] is not None else '' for r in rows]

#compute embeddings
embeddings_title = model.encode(titles, show_progress_bar = True)
#pair each title with its summary and join them (using tilde as separator)
embeddings_title_summary = model.encode([t + ' ~ ' + s for t,s in zip(titles, summaries)], show_progress_bar = True)

#build FAISS indices
dim = embeddings_title.shape[1]
idx_title = faiss.IndexFlatL2(dim)
idx_title.add(embeddings_title.astype(np.float32))
idx_summary = faiss.IndexFlatL2(dim)
idx_summary.add(embeddings_title_summary.astype(np.float32))

#save indices
faiss.write_index(idx_title, str(PATH_IDX_TITLE))
faiss.write_index(idx_summary, str(PATH_IDX_SUMMARY))

print('indices saved, dim =', dim, 'vectors =', idx_title.ntotal)


#define retrieval function
def retrieve(query, index, ids, k=5):
    '''
    model.encode() converts the query string to an embedding vector.
    index.search(query_embedding, k) finds the k nearest vectors in the FAISS index.
    The functio nreturns a list of tuples with the article id, title, and distance
    '''
    query_embedding = model.encode([query]).astype(np.float32)
    distances, positions = index.search(query_embedding, k)
    results = []

    for dist, pos in zip(distances[0], positions[0]):
        article_id = ids[pos]
        row = conn.execute('SELECT title, summary FROM articles WHERE id = ?',(article_id,)).fetchone()
        results.append((article_id, row[0], row[1], dist))
    return results

#test query
query = 'how to tie a shoe'

print('TITLE INDEX RESULTS:')
for art_id, title, summary, dist in retrieve(query, idx_title, ids):
    print(f'[{art_id}] {title} (dist={dist:.3f})')


print('TITLE+SUMMARY INDEX RESULTS:')
for art_id, title, summary, dist in retrieve(query, idx_summary, ids):
    print(f'[{art_id}] {title} (dist={dist:.3f})')


