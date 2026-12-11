import numpy as np
from google import genai
from dotenv import load_dotenv
import chromadb
import os
from dotenv import load_dotenv
from collections import defaultdict
from config import Config ,VIDEO_DB

load_dotenv()

aiClient = genai.Client(api_key=os.environ['GOOGLE_API_KEY'])

client = chromadb.PersistentClient(path=VIDEO_DB)
frame_col = client.get_or_create_collection(
    name="frames", metadata={"hnsw:space": "cosine"}
)
chunk_col = client.get_or_create_collection(
    name="video_chunks", metadata={"hnsw:space": "cosine"})


def rrf(frames, caps, k=60):
    scores = defaultdict(float)
    windows = {}
    caption_docs = defaultdict(list)

    for rank, item in enumerate(frames, start=1):
        m = item["metadata"]
        key = (m["video"], m["start_sec"], m["end_sec"])
        windows[key] = m
        scores[key] += 1 / (k + rank)

    used = set()
    for rank, item in enumerate(caps, start=1):
        m = item["metadata"]
        key = (m["video"], m["start_sec"], m["end_sec"])
        windows.setdefault(key, m)  # keeps window even if frames missed it
        caption_text = item.get("document") or m.get("caption")
        if caption_text:
            caption_docs[key].append(caption_text)
        if key not in used:
            scores[key] += 1 / (k + rank)
            used.add(key)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "metadata": windows[key],
            "captions": caption_docs[key],
            "score": s,
        }
        for key, s in ranked
    ]










def get_video_frames(chunks,query_embd):
    temp_result=[]
    unique=set()
    final_res=[]
    # keep the first rank chunk of each video
    for chk in chunks:
        if chk['metadata']['video'] not in unique:
             unique.add(chk['metadata']['video'])
             temp_result.append(chk)
        else:
             continue
    for res in temp_result:
        vid_frm=frame_col.get(where={
            '$and':[
                {'vid_id':res['metadata']['video']},
                {'sec':{'$gte':res['metadata']['start_sec']}},
                {'sec':{'$lt':res['metadata']['end_sec']}} #frame index start from 0-4... so used < not (<=) 
            ]
        },include=["embeddings", "documents", "metadatas"]
        )
        if vid_frm['ids']:
            sort_frm = sorted(zip(vid_frm["metadatas"], vid_frm["embeddings"]), key=lambda p: p[0]["sec"])
            embd = np.array([e[1] for e in sort_frm])
            scores = embd @ query_embd.reshape(-1)
            best_idx = int(np.argmax(scores))
            best_meta = dict(sort_frm[best_idx][0]) # extracting metedata only
            final_res.append({
                 "vid_id": best_meta["vid_id"],
                 "sec": int(best_meta["sec"]),
                 "video_path": res["metadata"]["video_path"],
                 "chunk_start": int(res["metadata"]["start_sec"]),
                "chunk_end": int(res["metadata"]["end_sec"]),
                "rrf_score": float(res["score"]),
                "frame_score": float(scores[best_idx]),
                        })
    return final_res




        
def get_video_chunks(query_embd=None):
  
    chunk_col_result = chunk_col.query(
        query_embeddings=[query_embd],
        where={"type": "frames"},
        include=[ "metadatas", "distances"]
        )
    cap_col_result = chunk_col.query(
            query_embeddings=[query_embd],
            where={"type": "caption"},
            include=["metadatas", "distances"]
            )

    FRAME_MARGIN = 0.08
    FRAME_MAX_DIST = 0.60

    CAP_MARGIN = 0.10  
    CAP_MAX_DIST=0.50
    frame_dist=chunk_col_result["distances"][0]
    cap_dist=cap_col_result["distances"][0]

    CHUNK_THRESHOLD = min(frame_dist[0] +FRAME_MARGIN,FRAME_MAX_DIST) if frame_dist else 0.0
    CAP_THRESHOLD = min(cap_dist[0] +CAP_MARGIN,CAP_MAX_DIST) if cap_dist else 0.0

    filtered_results_fchunk = []
    filtered_results_cap = []
    for  meta, dist in zip(
        chunk_col_result["metadatas"][0], 
        chunk_col_result["distances"][0]
    ):
        if dist <= CHUNK_THRESHOLD:
            filtered_results_fchunk.append({
                "metadata": meta,
                "distance": dist
            })
            print("\n\n-----------------------")
            
            print("METADATA-->",meta)

    for  meta, dist in zip(
            cap_col_result["metadatas"][0], 
            cap_col_result["distances"][0]
        ):
            if dist <= CAP_THRESHOLD:
                filtered_results_cap.append({
                    "metadata": meta,
                    "distance": dist
                })
                print("METADATA-->",meta)

    # print(type(filtered_results_fchunk[0]), filtered_results_fchunk[0])
    # print(type(filtered_results_cap[0]), filtered_results_cap[0])
    top = rrf(filtered_results_fchunk, filtered_results_cap)
    return top

# main pipeline Function
def retrival_pipline(query:str):
    if not query.strip():
        return [None]
    query_embd = Config.model.encode(inputs=query,prompt_name="SearchQuery",normalize_embeddings=True)
    chunkcol=get_video_chunks(query_embd)
    res = get_video_frames(chunkcol,query_embd)
    return res
    


if __name__ == "__main__":
    embd = Config.model.encode(inputs="greenscreen",prompt_name="SearchQuery",normalize_embeddings=True)
    chunkcol=get_video_chunks(embd)
    res = get_video_frames(chunkcol,embd)
    [print(s) for s in res]
   
# ## THE GOALS
# 1 get the top 5 chunk from the video_chunks collection and by filtering the frames summary and then top 5 captions
# 2 now perform Reciprocal Rank Fusion to get combine result 
# 3 now based on the result we get frame and use dot product(cosine similerty) to find thebest sec to shows 
# ## use threshold to get chunks 
