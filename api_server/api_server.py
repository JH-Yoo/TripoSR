#!/usr/bin/env python3
"""
TripoSR API Server with Subprocess
3D mesh generation service using subprocess for complete isolation
"""

import os
import uuid
import time
import threading
import queue
import subprocess
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel
import uvicorn
import aiofiles
from PIL import Image

# Shared directories and database
jobs_db: Dict[str, Dict[str, Any]] = {}
jobs_lock = threading.Lock()

# Use absolute paths relative to TripoSR root directory
BASE_DIR = Path(__file__).parent.parent
AVATARS_DIR = BASE_DIR / "avatars"  # Unified avatar storage
JOB_DIR = BASE_DIR / "job_data"

# Create directories
AVATARS_DIR.mkdir(exist_ok=True)
JOB_DIR.mkdir(exist_ok=True)

# Thumbnail settings
THUMBNAIL_SIZE = (256, 256)

# Job processing queue
job_queue = queue.Queue()
processing_thread = None
current_processing_job = None

# Status cache for fast responses
status_cache = {}
status_cache_lock = threading.Lock()

class JobStatus(BaseModel):
    job_id: str
    status: str  # "queued", "processing", "completed", "failed"
    progress: int  # 0-100
    message: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    download_url: Optional[str] = None
    error: Optional[str] = None
    queue_position: Optional[int] = None
    estimated_start_time: Optional[str] = None
    estimated_completion_time: Optional[str] = None
    total_queued: Optional[int] = None  # Total number of jobs in queue
    total_processing: Optional[int] = None  # Total number of jobs processing

class QueueStatus(BaseModel):
    total_jobs: int
    queued_jobs: int
    processing_job: Optional[str] = None
    completed_jobs: int
    failed_jobs: int
    queue: List[str]

def update_job_progress(job_id: str, progress: int, message: str, status: str = "processing"):
    """Update job progress in database and cache"""
    with jobs_lock:
        if job_id in jobs_db:
            jobs_db[job_id].update({
                "progress": progress,
                "message": message,
                "status": status
            })

    # Update cache
    update_status_cache(job_id,
        progress=progress,
        message=message,
        status=status
    )

def update_status_cache(job_id: str, **updates):
    """Update status cache for a job"""
    with status_cache_lock:
        if job_id not in status_cache:
            status_cache[job_id] = {}
        status_cache[job_id].update(updates)

def get_cached_status(job_id: str) -> Optional[dict]:
    """Get cached status for a job"""
    with status_cache_lock:
        return status_cache.get(job_id, {}).copy() if job_id in status_cache else None

def create_thumbnail(image_path: Path, thumbnail_path: Path):
    """Create thumbnail from uploaded image"""
    try:
        with Image.open(image_path) as img:
            # Convert RGBA to RGB if needed
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                img = background

            # Create thumbnail
            img.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
            img.save(thumbnail_path, 'JPEG', quality=85, optimize=True)

        print(f"Created thumbnail: {thumbnail_path}")
        return True
    except Exception as e:
        print(f"Failed to create thumbnail: {e}")
        return False

def process_job_subprocess(job_id: str, image_path: str, texture_resolution: int = 2048):
    """Process job using subprocess to avoid GIL issues"""
    try:
        update_job_progress(job_id, 5, "Starting subprocess...")

        # Create job data file
        job_data = {
            "job_id": job_id,
            "image_path": image_path,
            "texture_resolution": texture_resolution,
            "output_dir": str(AVATARS_DIR / job_id)
        }

        job_file = JOB_DIR / f"{job_id}.json"
        with open(job_file, 'w') as f:
            json.dump(job_data, f)

        update_job_progress(job_id, 10, "Running 3D generation subprocess...")

        # Run subprocess
        script_path = Path(__file__).parent / "worker_script.py"

        result = subprocess.run(
            [
                "C:/Workspace/TripoSR/venv39/Scripts/python.exe",
                str(script_path),
                str(job_file)
            ],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout
            cwd="C:/Workspace/TripoSR"
        )

        if result.returncode == 0:
            # Parse progress updates from stdout
            output_lines = result.stdout.strip().split('\n')
            for line in output_lines:
                if line.startswith("PROGRESS:"):
                    try:
                        progress_data = json.loads(line[9:])  # Remove "PROGRESS:" prefix
                        update_job_progress(
                            job_id,
                            progress_data["progress"],
                            progress_data["message"],
                            progress_data.get("status", "processing")
                        )
                    except json.JSONDecodeError:
                        pass

            # Job completed successfully
            with jobs_lock:
                jobs_db[job_id].update({
                    "status": "completed",
                    "progress": 100,
                    "message": "Completed successfully!",
                    "completed_at": datetime.now(),
                    "download_url": f"/download/{job_id}/mesh.glb"
                })

            update_status_cache(job_id,
                status="completed",
                progress=100,
                message="Completed successfully!",
                completed_at=datetime.now(),
                download_url=f"/download/{job_id}/mesh.glb"
            )

        else:
            error_msg = result.stderr or "Subprocess failed"
            with jobs_lock:
                jobs_db[job_id].update({
                    "status": "failed",
                    "error": error_msg,
                    "message": f"Generation failed: {error_msg}",
                    "completed_at": datetime.now()
                })

            update_status_cache(job_id,
                status="failed",
                error=error_msg,
                message=f"Generation failed: {error_msg}",
                completed_at=datetime.now()
            )

        # Clean up job file
        job_file.unlink(missing_ok=True)

    except subprocess.TimeoutExpired:
        error_msg = "Job timed out after 5 minutes"
        with jobs_lock:
            jobs_db[job_id].update({
                "status": "failed",
                "error": error_msg,
                "message": f"Generation failed: {error_msg}",
                "completed_at": datetime.now()
            })

        update_status_cache(job_id,
            status="failed",
            error=error_msg,
            message=f"Generation failed: {error_msg}",
            completed_at=datetime.now()
        )

    except Exception as e:
        error_msg = str(e)
        with jobs_lock:
            jobs_db[job_id].update({
                "status": "failed",
                "error": error_msg,
                "message": f"Generation failed: {error_msg}",
                "completed_at": datetime.now()
            })

        update_status_cache(job_id,
            status="failed",
            error=error_msg,
            message=f"Generation failed: {error_msg}",
            completed_at=datetime.now()
        )

def queue_processor():
    """Background thread that processes jobs from queue using subprocess"""
    global current_processing_job

    print("Queue processor thread started")

    while True:
        try:
            # Get next job from queue (blocking)
            job_data = job_queue.get(timeout=1)

            if job_data is None:  # Shutdown signal
                break

            job_id = job_data["job_id"]
            current_processing_job = job_id

            print(f"Processing job {job_id}")

            # Update status to processing
            with jobs_lock:
                jobs_db[job_id]["status"] = "processing"
                jobs_db[job_id]["queue_position"] = None
                jobs_db[job_id]["message"] = "Starting 3D generation..."

            update_status_cache(job_id,
                status="processing",
                queue_position=None,
                message="Starting 3D generation...",
                estimated_start_time=None,
                estimated_completion_time=None
            )

            # Process the job using subprocess
            process_job_subprocess(
                job_id,
                job_data["image_path"],
                job_data["texture_resolution"]
            )

            current_processing_job = None

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error in queue processor: {e}")
            if current_processing_job:
                with jobs_lock:
                    jobs_db[current_processing_job]["status"] = "failed"
                    jobs_db[current_processing_job]["error"] = str(e)
                    jobs_db[current_processing_job]["completed_at"] = datetime.now()

                update_status_cache(current_processing_job,
                    status="failed",
                    error=str(e),
                    completed_at=datetime.now()
                )
                current_processing_job = None

    print("Queue processor thread shutting down...")

def load_existing_jobs():
    """Load existing jobs from avatars directory on server startup"""
    global jobs_db

    print("Loading existing jobs from disk...")

    # Scan avatars directory for completed jobs
    if AVATARS_DIR.exists():
        for job_dir in AVATARS_DIR.iterdir():
            if job_dir.is_dir():
                job_id = job_dir.name
                glb_file = job_dir / "mesh.glb"

                if glb_file.exists():
                    with jobs_lock:
                        if job_id not in jobs_db:
                            jobs_db[job_id] = {
                                "job_id": job_id,
                                "status": "completed",
                                "progress": 100,
                                "message": "Completed (loaded from disk)",
                                "created_at": datetime.fromtimestamp(glb_file.stat().st_mtime),
                                "completed_at": datetime.fromtimestamp(glb_file.stat().st_mtime),
                                "download_url": f"/download/{job_id}/mesh.glb",
                                "error": None,
                                "queue_position": None
                            }

                            # Update cache
                            update_status_cache(job_id,
                                status="completed",
                                progress=100,
                                message="Completed (loaded from disk)",
                                created_at=datetime.fromtimestamp(glb_file.stat().st_mtime),
                                completed_at=datetime.fromtimestamp(glb_file.stat().st_mtime),
                                download_url=f"/download/{job_id}/mesh.glb"
                            )

                            print(f"  Loaded completed job: {job_id}")

    print(f"Loaded {len(jobs_db)} existing jobs from disk")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for FastAPI"""
    global processing_thread

    # Startup
    print("Starting subprocess-based API server...")

    # Load existing jobs from disk
    load_existing_jobs()

    # Start queue processor thread
    print("Starting queue processor thread...")
    processing_thread = threading.Thread(target=queue_processor, daemon=True)
    processing_thread.start()

    print("Subprocess-based API server initialization complete!")

    yield

    # Shutdown
    print("Shutting down subprocess-based API server...")
    job_queue.put(None)  # Signal worker to stop
    if processing_thread:
        processing_thread.join(timeout=5)

app = FastAPI(
    title="TripoSR 3D Generation API - Subprocess",
    description="Generate 3D meshes with textures from single images using subprocess",
    version="5.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/generate", response_model=Dict[str, Any])
async def generate_mesh(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    texture_resolution: int = 2048
):
    """
    Upload an image and queue 3D mesh generation using subprocess
    Returns job_id immediately for tracking progress
    """
    # Validate file type quickly
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Generate unique job ID immediately
    job_id = str(uuid.uuid4())

    # Create job directory
    job_dir = AVATARS_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    # Determine file extension
    original_ext = Path(file.filename).suffix.lower()
    if not original_ext:
        original_ext = '.jpg'

    original_path = job_dir / f"original{original_ext}"
    thumbnail_path = job_dir / "thumbnail.jpg"

    # Initialize job record immediately
    job_data_record = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "Job queued",
        "created_at": datetime.now(),
        "completed_at": None,
        "download_url": None,
        "error": None,
        "queue_position": None,
        "estimated_start_time": None,
        "estimated_completion_time": None
    }

    with jobs_lock:
        jobs_db[job_id] = job_data_record

    # Initialize cache
    cache_data = {k: v for k, v in job_data_record.items() if k != 'job_id'}
    update_status_cache(job_id, **cache_data)

    # Save original file
    async with aiofiles.open(original_path, 'wb') as f:
        content = await file.read()
        await f.write(content)

    # Create thumbnail in background
    try:
        create_thumbnail(original_path, thumbnail_path)
    except Exception as e:
        print(f"Failed to create thumbnail for {job_id}: {e}")

    # Add to queue
    job_data = {
        "job_id": job_id,
        "image_path": str(original_path),
        "texture_resolution": texture_resolution
    }
    job_queue.put(job_data)

    # Update queue position
    queue_position = job_queue.qsize()
    avg_job_time = 30
    wait_time_seconds = (queue_position - 1) * avg_job_time

    with jobs_lock:
        jobs_db[job_id]["queue_position"] = queue_position
        jobs_db[job_id]["message"] = f"Job queued at position {queue_position}"

    # Update cache with calculated values
    update_status_cache(job_id,
        queue_position=queue_position,
        message=f"Job queued at position {queue_position}",
        estimated_start_time=f"In approximately {wait_time_seconds} seconds",
        estimated_completion_time=f"In approximately {wait_time_seconds + avg_job_time} seconds"
    )

    # Return immediately
    return {
        "job_id": job_id,
        "message": "Job queued successfully",
        "queue_position": queue_position,
        "estimated_wait_time": f"{queue_position * 30} seconds"
    }

@app.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """Get job status and progress (fast cached response)"""
    # Check if job exists in database first
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(status_code=404, detail="Job not found")

        # Always get the latest data from database
        db_data = dict(jobs_db[job_id])

        # Get current queue statistics
        queued_count = len([j for j in jobs_db.values() if j["status"] == "queued"])
        processing_count = len([j for j in jobs_db.values() if j["status"] == "processing"])

    # Try to get cached status for additional fields
    cached_status = get_cached_status(job_id)

    # Merge database data with cached data, prioritizing database for core fields
    if cached_status:
        # Use database data as base, add cached fields that might not be in db
        final_data = db_data.copy()
        final_data.update({
            "queue_position": cached_status.get("queue_position"),
            "estimated_start_time": cached_status.get("estimated_start_time"),
            "estimated_completion_time": cached_status.get("estimated_completion_time")
        })
    else:
        # No cache data, use database only
        final_data = db_data.copy()

    # Add current queue information
    final_data.update({
        "total_queued": queued_count,
        "total_processing": processing_count
    })

    # Ensure job_id is always present
    final_data["job_id"] = job_id

    # Update cache with the final data
    cache_data = {k: v for k, v in final_data.items() if k != 'job_id'}
    update_status_cache(job_id, **cache_data)

    return JobStatus(**final_data)

@app.get("/queue/status", response_model=QueueStatus)
async def get_queue_status():
    """Get overall queue status (fast response)"""
    with jobs_lock:
        queued_count = len([j for j in jobs_db.values() if j["status"] == "queued"])
        processing_count = len([j for j in jobs_db.values() if j["status"] == "processing"])
        completed_count = len([j for j in jobs_db.values() if j["status"] == "completed"])
        failed_count = len([j for j in jobs_db.values() if j["status"] == "failed"])

    return QueueStatus(
        total_jobs=len(jobs_db),
        queued_jobs=queued_count,
        processing_job=current_processing_job,
        completed_jobs=completed_count,
        failed_jobs=failed_count,
        queue=[f"Queue size: {job_queue.qsize()}"]
    )

@app.get("/download/{job_id}/{filename}")
async def download_result(job_id: str, filename: str):
    """Download generated GLB file"""
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(status_code=404, detail="Job not found")

        job = jobs_db[job_id]
        if job["status"] != "completed":
            raise HTTPException(status_code=400, detail="Job not completed yet")

    # Only support mesh.glb now
    file_path = AVATARS_DIR / job_id / "mesh.glb"

    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    return FileResponse(
        path=str(file_path),
        filename="mesh.glb",
        media_type="model/gltf-binary"
    )

@app.get("/jobs")
async def list_jobs():
    """List all jobs with their status"""
    with jobs_lock:
        jobs_summary = []
        for job_id, job in jobs_db.items():
            jobs_summary.append({
                "job_id": job_id,
                "status": job["status"],
                "created_at": job["created_at"],
                "queue_position": job.get("queue_position")
            })

    return {
        "jobs": jobs_summary,
        "total": len(jobs_db),
        "queue_size": job_queue.qsize()
    }

@app.delete("/job/{job_id}")
async def delete_job(job_id: str):
    """Delete job and its files"""
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(status_code=404, detail="Job not found")

        # Delete from database
        del jobs_db[job_id]

    # Delete job directory
    job_dir = AVATARS_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir)

    return {"message": "Job deleted"}

@app.get("/api/avatar/list")
async def list_avatars():
    """List all avatars with thumbnails"""
    with jobs_lock:
        avatars = []

        for job_id, job in jobs_db.items():
            if job["status"] == "completed":
                job_dir = AVATARS_DIR / job_id
                glb_file = job_dir / "mesh.glb"
                thumbnail_file = job_dir / "thumbnail.jpg"

                # Check if files exist
                if not glb_file.exists():
                    continue

                file_size = glb_file.stat().st_size
                created_time = glb_file.stat().st_mtime

                # Thumbnail URL if thumbnail exists
                thumbnail_url = f"/api/avatar/thumbnail/{job_id}" if thumbnail_file.exists() else None

                avatars.append({
                    "job_id": job_id,
                    "thumbnail_url": thumbnail_url,
                    "created": created_time,
                    "size": file_size,
                    "cached": True,
                    "status": "completed"
                })

        # Sort by creation time (newest first)
        avatars.sort(key=lambda x: x["created"], reverse=True)

        return {
            "avatars": avatars,
            "total": len(avatars)
        }

@app.get("/api/avatar/thumbnail/{job_id}")
async def get_avatar_thumbnail(job_id: str):
    """Get thumbnail image"""
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(status_code=404, detail="Job not found")

    # Get thumbnail file
    thumbnail_path = AVATARS_DIR / job_id / "thumbnail.jpg"

    if not thumbnail_path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")

    return FileResponse(
        path=str(thumbnail_path),
        media_type="image/jpeg",
        filename=f"{job_id}_thumbnail.jpg"
    )

@app.post("/api/avatar/generate")
async def generate_avatar(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    texture_resolution: int = 2048
):
    """Generate avatar (alias for /generate endpoint for web client compatibility)"""
    return await generate_mesh(background_tasks, image, texture_resolution)

@app.get("/api/avatar/status/{job_id}")
async def get_avatar_status(job_id: str):
    """Get avatar generation status (alias for compatibility)"""
    return await get_job_status(job_id)

@app.get("/api/avatar/download/{job_id}/{filename}")
async def download_avatar(job_id: str, filename: str):
    """Download avatar GLB file (alias for compatibility)"""
    return await download_result(job_id, filename)

@app.delete("/api/avatar/{job_id}")
async def delete_avatar(job_id: str):
    """Delete avatar (alias for compatibility)"""
    return await delete_job(job_id)

@app.get("/")
async def root():
    """API health check"""
    return {
        "message": "TripoSR 3D Generation API - Subprocess",
        "version": "5.0.0",
        "status": "running",
        "queue_size": job_queue.qsize(),
        "processing": current_processing_job is not None
    }

if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8007,
        reload=False
    )