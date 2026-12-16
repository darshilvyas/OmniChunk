import os
from collections import defaultdict

import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai

from config import Config, VIDEO_DB

load_dotenv()

aiClient = genai.Client(
    api_key=os.environ["GOOGLE_API_KEY"],
    http_options={"api_version": "v1beta"},
)
DECISION_MODEL = "gemini-decision-1"
DECISION_MIN_PROB = 0.50
DECISION_MARGIN = 0.25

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




        
def rerank_and_filter_chunks(query: str, fused_chunks: list) -> list:
    if not fused_chunks:
        return []

    # Batch-fetch target, previous, and next captions (needed for frames-only hits and before/after queries)
    needed_ids = set()
    chunk_keys = []
    for item in fused_chunks:
        m = item["metadata"]
        vid_id = m["video"]
        c_idx = int(m["chunk_id"].rsplit("_chunk_", 1)[1]) #a201a10251b50b2f_chunk_2  so we got 2
        prev_id = f"{vid_id}_chunk_{c_idx - 1}_cap" if c_idx > 0 else None
        curr_id = f"{vid_id}_chunk_{c_idx}_cap"
        next_id = f"{vid_id}_chunk_{c_idx + 1}_cap"
        needed_ids.update(k for k in (prev_id, curr_id, next_id) if k)
        chunk_keys.append((prev_id, curr_id, next_id))

    fetched = chunk_col.get(ids=list(needed_ids), include=["documents"])
    doc_map = dict(zip(fetched["ids"], fetched["documents"]))

    candidate_blocks = []
    questions = {}
    for idx, (item, (prev_id, curr_id, next_id)) in enumerate(zip(fused_chunks, chunk_keys)):
        m = item["metadata"]
        start_sec, end_sec = int(m["start_sec"]), int(m["end_sec"])
        target_cap = doc_map.get(curr_id) or (item.get("captions") or [""])[0]
        prev_cap = doc_map.get(prev_id, "") if prev_id else ""
        next_cap = doc_map.get(next_id, "")

        lines = [f"Candidate [{idx}] (video={m['video']}, t={start_sec}s-{end_sec}s):"]
        if prev_cap:
            lines.append(f"  Previous chunk (read-only context): {prev_cap}")
        lines.append(f"  TARGET CHUNK [{idx}] (evaluate THIS chunk): {target_cap}")
        if next_cap:
            lines.append(f"  Next chunk (read-only context): {next_cap}")
        candidate_blocks.append("\n".join(lines))

        questions[f"cand_{idx}"] = {
            "type": "noul",
            "instructions": (
                f"Does TARGET CHUNK [{idx}] satisfy ALL entities, actions, and temporal constraints "
                f"(such as 'after', 'before', 'during') in: '{query}'? "
                f"Use Previous/Next chunks ONLY as read-only temporal context; answer YES only if TARGET CHUNK [{idx}] matches."
            ),
            "criteria": {
                "true_description": f"All conditions and temporal order in '{query}' hold for TARGET CHUNK [{idx}].",
                "false_description": "Partial match, wrong timing/order, only in neighbor context, or unrelated.",
            },
        }
    print("\n\n\nQUERYYYYYY---->>>>>\n",query,"\n\n\n",doc_map)
    resp = aiClient.decisions.create(
        model=DECISION_MODEL,
        input=f"User Search Query: {query}\n\n" + "\n\n".join(candidate_blocks),
        questions=questions,
    )
    print("\n\n\nAnswersss",resp.answers)
    for idx, item in enumerate(fused_chunks):
        item["decision_score"] = float(resp.answers[f"cand_{idx}"].noul)

    reranked = sorted(
        fused_chunks,
        key=lambda item: (item["decision_score"], float(item["score"])),
        reverse=True,
    )

    top_prob = reranked[0]["decision_score"]
    if top_prob < DECISION_MIN_PROB:
        return []

    keep_threshold = max(top_prob - DECISION_MARGIN, DECISION_MIN_PROB)
    return [item for item in reranked if item["decision_score"] >= keep_threshold]


def get_video_chunks(query_embd=None, query: str = ""):
  
    chunk_col_result = chunk_col.query(
        query_embeddings=[query_embd],
        where={"type": "frames"},
        include=[ "metadatas", "distances"],n_results=20
        )
    cap_col_result = chunk_col.query(
            query_embeddings=[query_embd],
            where={"type": "caption"},
            include=["metadatas", "distances", "documents"],n_results=20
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

    for meta, dist, doc in zip(
            cap_col_result["metadatas"][0], 
            cap_col_result["distances"][0],
            cap_col_result["documents"][0]
        ):
            if dist <= CAP_THRESHOLD:
                filtered_results_cap.append({
                    "metadata": meta,
                    "distance": dist,
                    "document": doc,
                })
                print("METADATA-->",meta)

    top = rrf(filtered_results_fchunk, filtered_results_cap)
    return rerank_and_filter_chunks(query, top)

# main pipeline Function
def retrival_pipline(query:str):
    if not query.strip():
        return [None]
    query_embd = Config.model.encode(inputs=query,prompt_name="SearchQuery",normalize_embeddings=True)
    chunkcol=get_video_chunks(query_embd,query)
    res = get_video_frames(chunkcol,query_embd=query_embd)
    return res
    


if __name__ == "__main__":
    embd = Config.model.encode(inputs="greenscreen",prompt_name="SearchQuery",normalize_embeddings=True)
    chunkcol=get_video_chunks(embd,"greenscreen")
    res = get_video_frames(chunkcol,embd)
    [print(s) for s in res]
   
# ## THE GOALS
# 1 get the top 5 chunk from the video_chunks collection and by filtering the frames summary and then top 5 captions
# 2 now perform Reciprocal Rank Fusion to get combine result 
# 3 now based on the result we get frame and use dot product(cosine similerty) to find thebest sec to shows 
# ## use threshold to get chunks 
