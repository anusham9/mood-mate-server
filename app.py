from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os, tempfile, subprocess
import mlx_whisper

app = FastAPI()

# allow your dev origins — add/remove as needed
ALLOWED_ORIGINS = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)


def to_wav16k(src, dst):
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", "16000", "-f", "wav", dst],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


MODEL = os.getenv("MLX_WHISPER_MODEL", "base")


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    try:
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, file.filename or "audio.webm")
            out_path = os.path.join(td, "audio.wav")
            with open(in_path, "wb") as f:
                f.write(await file.read())

            to_wav16k(in_path, out_path)
            result = mlx_whisper.transcribe(
                out_path, path_or_hf_repo=f"mlx-community/whisper-{MODEL}"
            )
            text = (result.get("text") or "").strip()
            return JSONResponse({"text": text})
    except FileNotFoundError as e:
        # raised when ffmpeg is missing
        raise HTTPException(
            status_code=500,
            detail="ffmpeg not found. Install it and restart the server.",
        ) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
