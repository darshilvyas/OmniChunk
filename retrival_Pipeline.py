from PIL import Image
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib
import torch
import os
from dotenv import load_dotenv
from collections import defaultdict


def rrf(frames, caps, k=60):
    # frames, caps = lists of {"document", "metadata", "distance"}, in rank order
    scores = defaultdict(float)
    frame_items = {}
    caption_docs = defaultdict(list)

    for rank, item in enumerate(frames, start=1):
        m = item["metadata"]
        #Creating a unique window key
        key = (m["video"], m["start_sec"], m["end_sec"])
        frame_items[key] = item 
        scores[key] += 1 / (k + rank)
    print("\n\nSCOREEE-->",scores,"\n\n\n\n")
    print("\n\nFRAME-->",frame_items,"\n\n\n\n")

    used = set()
    for rank, item in enumerate(caps, start=1):
        m = item["metadata"]
        for (vid, s, e) in frame_items:
            if vid == m["video"] and s <= m["start_sec"] < e:
                key = (vid, s, e)
                caption_docs[key].append(item["document"])
                if key not in used:          # count each window once per list
                    scores[key] += 1 / (k + rank)
                    used.add(key)
                break
    
    print("\n\nSCOREEE-->",scores,"\n\n\n\n")
    print("\n\nCAPPP-->",caption_docs,"\n\n\n\n")
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "metadata": frame_items[key]["metadata"],
            "frames_doc": frame_items[key]["document"],
            "captions": caption_docs[key],
            "score": s,
        }
        for key, s in ranked
    ]







load_dotenv()

aiClient = genai.Client(api_key=os.environ['GOOGLE_API_KEY'])

client = chromadb.PersistentClient(path="./Vision_RAG/video_db")
frame_col = client.get_or_create_collection(
    name="frames", metadata={"hnsw:space": "cosine"}
)
chunk_col = client.get_or_create_collection(
    name="video_chunks", metadata={"hnsw:space": "cosine"})

# load initally For faster throughput
model = SentenceTransformer(
    "google/embeddinggemma-2",
    device="cuda",
    model_kwargs={"dtype": torch.bfloat16},
)
print(model.device)   # should print cuda:0

def get_video_frames(chunks):
    pass
def get_video_chunks(query_embd=None):
  
    chunk_col_result = chunk_col.query(
        query_embeddings=[query_embd],
        where={"type": "frames"},
        include=["embeddings", "documents", "metadatas", "distances"]
        )
    cap_col_result = chunk_col.query(
            query_embeddings=[query_embd],
            where={"type": "caption"},
            include=["embeddings", "documents", "metadatas", "distances"]
            )


    CAP_THRESHOLD = 0.45  # Keep results with cosine distance <= 0.3
    CHUNK_THRESHOLD=0.38 
    print(chunk_col_result["distances"])
    print(cap_col_result["distances"])
    filtered_results_fchunk = []
    filtered_results_cap = []
    for doc, meta, dist in zip(
        chunk_col_result["embeddings"][0], 
        chunk_col_result["metadatas"][0], 
        chunk_col_result["distances"][0]
    ):
        if dist <= CHUNK_THRESHOLD:
            filtered_results_fchunk.append({
                "document": doc,
                "metadata": meta,
                "distance": dist
            })
            print("\n\n-----------------------")
            
            print("METADATA-->",meta)

    for doc, meta, dist in zip(
            cap_col_result["embeddings"][0], 
            cap_col_result["metadatas"][0], 
            cap_col_result["distances"][0]
        ):
            if dist <= CAP_THRESHOLD:
                filtered_results_cap.append({
                    "document": doc,
                    "metadata": meta,
                    "distance": dist
                })
                print("METADATA-->",meta)

    # print(type(filtered_results_fchunk[0]), filtered_results_fchunk[0])
    # print(type(filtered_results_cap[0]), filtered_results_cap[0])
    top = rrf(filtered_results_fchunk, filtered_results_cap)
    [ print(t['metadata'],t['score']) for t in top]
   



if __name__ == "__main__":
    embd = model.encode(inputs="github",prompt_name="SearchQuery",normalize_embeddings=True)
    get_video_chunks(embd)

# ## THE GOALS
# 1 get the top 5 chunk from the video_chunks collection and by filtering the frames summary and then top 5 captions
# 2 now perform Reciprocal Rank Fusion to get combine result 
# 3 now based on the result we get frame and use dot product(cosine similerty) to find thebest sec to shows 
# ## use threshold to get chunks 
