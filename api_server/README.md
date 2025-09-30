# TripoSR API Server

This directory contains the TripoSR 3D mesh generation API server.

## Files

- `api_server.py` - Main FastAPI server with subprocess-based job processing
- `worker_script.py` - Subprocess worker script for 3D mesh generation
- `requirements.txt` - API server specific dependencies

## Running the Server

```bash
cd api_server
python api_server.py
```

The server will start on port 8006 by default.

## API Endpoints

- `POST /generate` - Submit image for 3D mesh generation
- `GET /status/{job_id}` - Check job status
- `GET /download/{job_id}/{filename}` - Download generated GLB file
- `GET /jobs` - List all jobs
- `DELETE /job/{job_id}` - Delete a job

## Features

- Subprocess isolation for complete GPU memory management
- Queue-based sequential processing
- Fast status responses with caching
- Immediate job ID return for non-blocking operation
- Progress tracking and error handling