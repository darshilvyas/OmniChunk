import os
import io
from pathlib import Path
import cv2
from PIL import Image
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib
import torch
import math
import time
from concurrent.futures import ThreadPoolExecutor

pool = ThreadPoolExecutor(max_workers=5)   # 5 gemini calls at once
pending = {}                               #have (chunk_id, base_meta)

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

# warm-up the first call is always slow
model.encode([{"image": Image.new("RGB", (224, 224))}])
WORKSPACE_PATH = "./Vision_RAG/video"

def is_workspace_ready():
    if(not Path.exists(Path("./Vision_RAG/video"))):
        Path("./Vision_RAG/video").mkdir(exist_ok=True,parents=True)

# need to handel by flask
# def get_video(video_path:str): 

def get_vid_id(video_path):
     return hashlib.md5(video_path.encode()).hexdigest()[:16]
     

def clear_video(vid_id):
    chunk_col.delete(where={"video": vid_id})
    frame_col.delete(where={"vid_id": vid_id})


def flush_captions(wait_all=False):
    # save captions that are ready & wait_all=True waits for the rest
    for fut in list(pending):
        if fut.done() or wait_all:
            chunk_id, meta = pending.pop(fut)
            try:
                # blocks until we got result 
                caption = fut.result()
            except Exception as e:
                print("caption failed:", chunk_id, e)
                continue
            if not caption:
                continue
            meta['caption'] = caption
            cap_vec = model.encode([caption], normalize_embeddings=True)[0]
            # add or replace
            chunk_col.upsert(
                ids=[f"{chunk_id}_cap"],
                embeddings=[cap_vec.tolist()],
                documents=[caption],
                metadatas=[{**meta, "type": "caption"}],
            )
            print("caption saved:", chunk_id)


def to_part(img, max_w=640, quality=80):
    img = shrink(img, max_w)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/webp")



def summurize_frame(images,context=""):
    context_line = f"Known context about this video: {context}" if context else ""

    PROMPT = """These are {n} frames from a short video clip, in time order.
    {context_line}

    Write ONE plain-text description for a search index. No headings, no bullets, no frame numbers.

    Cover, when visible:
    - Each person: apparent gender and age range, hair, clothing, expression, what they are doing, who they are looking at or talking to. If people look alike, tell them apart by position or action.
    - How many people (exact if clear, "about 10" for a crowd).
    - Key objects and any readable text (signs, subtitles, labels).
    - Setting, lighting, color style (black and white or color), camera shot (close-up, wide, over-the-shoulder).
    - What happens and what changes between frames.

    Rules:
    - Use short, concrete words a person would type when searching.
    - Never name anyone from their face. Use names only if they come from the known context or from text visible on screen.
    - Describe only what is visible. Never write "no", "none", or "not visible".
    - Keep it between 60 and 100 words.
    - After the description, add one line: Keywords: 8 to 12 comma-separated search terms."""
    
    print("Start AI SUMMARY...")
    response = aiClient.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[*images, PROMPT.format(n=len(images), context_line=context_line)],
    )
    print("STOP ai summary ->",response.text)
    return response.text



def get_frame(n,k=2):
    if n<=k:
        return list(range(n))

    return [round((i+0.5)*(n/k)-0.5) for i in range(k)]

def shrink(img, max_w=1024):
    if img.width <= max_w:
        return img
    h = int(img.height * max_w / img.width)
    return img.resize((max_w, h),Image.LANCZOS)


def index_5sec_chunk(video_name,video_path, chunk_idx, pil_frames):

    # it give 16  uniqe hexadecimal characters
    vid_id = get_vid_id(video_path)

    chunk_id = f"{vid_id}_chunk_{chunk_idx}"
    start_sec = chunk_idx * 5
    frame_inputs = [{"image":frm} for frm in pil_frames]
    print("START ENCODING....")
    t = time.perf_counter()
    frame_embs = model.encode(frame_inputs, batch_size=5, normalize_embeddings=True)
    print("encode:", round(time.perf_counter() - t, 2))
    print("STOP ENCODING...")

    # # summarize the frame into Captions For Summary Vector for Better Context Aware Findings..
    # t = time.perf_counter()
    # caption= summurize_frame([shrink(pil_frames[i]) for i in get_frame(len(pil_frames))])
    # print("aiiii:", round(time.perf_counter() - t, 2))
    # cap_embd = model.encode([caption],normalize_embeddings=True)[0]


    base_meta = {
        "video": vid_id,
        "video_path":video_path,
        "chunk_id": chunk_id,
        "start_sec": start_sec,
        "end_sec": start_sec + len(pil_frames),
    }


    # create 1 summary vector for 5-sec frames
    chunk_vec = frame_embs.mean(axis=0)
    chunk_vec = chunk_vec / np.linalg.norm(chunk_vec)

    print("CHUNK COLUMNS---->",chunk_vec)
    chunk_col.upsert(
        ids=[f"{chunk_id}_frames"],
        embeddings=chunk_vec.tolist(),
        metadatas=[ 
            {**base_meta, "type": "frames"}],
    )

    # store 5 individual frame in seprate collection
    sec_list = [start_sec + i for i in range(len(frame_embs))]
    frame_col.upsert(
        ids=[f"{vid_id}_f{s}" for s in sec_list],
        embeddings=frame_embs.tolist(),
        metadatas=[{"vid_id": vid_id, "sec": s} for s in sec_list],
    )

    # process captions in threadpool
    picks = [to_part(pil_frames[i]) for i in get_frame(len(pil_frames))]
    fut = pool.submit(summurize_frame, picks)
    pending[fut] = (chunk_id, base_meta)
    return



def process_video_frame(video_path=r"C:\Users\darsh\Downloads\03_Videos\Stock_Footage\Cinematic_Green_Screen_TV_Intro.mp4"):
    # clear the old video data if user process same video again 
    vid_id = get_vid_id(video_path)
    clear_video(vid_id)

    h = time.perf_counter()
    print("START PROCESSING...")
    video_name = Path(video_path).stem  
    PIL_frames=[]
    chunk_id=0
    cap = cv2.VideoCapture(video_path)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames/fps
    print("Duration-->",duration,"\n FPS-->",fps,"\nTOTAL_FRAME-->",total_frames)
    for sec in range(math.ceil(duration)):
        cap.set(cv2.CAP_PROP_POS_MSEC,sec * 1000)
        sucess,frame = cap.read()
        if sucess:
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            PIL_frames.append(Image.fromarray(rgb))              

            if len(PIL_frames) == 5:
                print("Processing Chunk --->",chunk_id)
                print("Processing NO of Frames --->",len(PIL_frames))
                index_5sec_chunk(video_name, video_path, chunk_id, PIL_frames)
                flush_captions()
                chunk_id += 1
                PIL_frames= []   
        else:
            break
    # call for left frames 
    if PIL_frames:
                index_5sec_chunk(video_name, video_path, chunk_id, PIL_frames)   
    flush_captions(wait_all=True)   
    print("total time ==",round(time.perf_counter()-h,2)) 
    cap.release()


if __name__ == '__main__':
    process_video_frame(r"C:\Users\darsh\Downloads\Video\GitHub Logo Lottie Animations Pack _ LottieFiles.mp4")
    # print(get_frame(5))
    # print(torch.cuda.is_available())      
    # print(torch.__version__)              
    # print(torch.cuda.get_device_name(0))  
