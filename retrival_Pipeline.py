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


def get_video_chunks(query_embd=None):
  
    chunk_col_result = chunk_col.query(
        query_embeddings=[query_embd],
        where={"type": "frames"},
        include=["embeddings", "documents", "metadatas", "distances"]
        )

    DISTANCE_THRESHOLD = 0.35  # Keep results with cosine distance <= 0.3
    print(chunk_col_result["distances"])
    filtered_results = []
    for doc, meta, dist in zip(
        chunk_col_result["embeddings"][0], 
        chunk_col_result["metadatas"][0], 
        chunk_col_result["distances"][0]
    ):
        if dist <= DISTANCE_THRESHOLD:
            filtered_results.append({
                "document": doc,
                "metadata": meta,
                "distance": dist
            })
            print("\n\n-----------------------")
            
            print("METADATA-->",meta)
   



if __name__ == "__main__":
    embd = model.encode(inputs="Allow Deny",prompt_name="SearchQuery",normalize_embeddings=True)
    get_video_chunks(embd)

# ## THE GOALS
# 1 get the top 5 chunk from the video_chunks collection and by filtering the frames summary and then top 5 captions
# 2 now perform Reciprocal Rank Fusion to get combine result 
# 3 now based on the result we get frame and use dot product(cosine similerty) to find thebest sec to shows 
# ## use threshold to get chunks 
