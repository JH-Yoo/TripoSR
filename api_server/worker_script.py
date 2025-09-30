#!/usr/bin/env python3
"""
Worker script for TripoSR 3D mesh generation
Runs as a separate subprocess to avoid GIL limitations
"""

import sys
import json
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from PIL import Image
import rembg
import xatlas
import trimesh
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground
from tsr.bake_texture import bake_texture

def print_progress(progress: int, message: str, status: str = "processing"):
    """Print progress in JSON format for parent process to parse"""
    progress_data = {
        "progress": progress,
        "message": message,
        "status": status
    }
    print(f"PROGRESS:{json.dumps(progress_data)}")

def main():
    if len(sys.argv) != 2:
        print("Usage: python worker_script.py <job_file.json>", file=sys.stderr)
        sys.exit(1)

    job_file = sys.argv[1]

    try:
        # Load job data
        with open(job_file, 'r') as f:
            job_data = json.load(f)

        job_id = job_data["job_id"]
        image_path = job_data["image_path"]
        texture_resolution = job_data["texture_resolution"]
        output_dir = Path(job_data["output_dir"])

        print_progress(10, "Initializing model...")

        # Initialize model
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(8192)
        model.to(device)

        print_progress(15, "Initializing background removal...")

        # Initialize rembg
        rembg_session = rembg.new_session()

        print_progress(20, "Processing image...")

        # Load and process image
        image = remove_background(Image.open(image_path), rembg_session)
        image = resize_foreground(image, ratio=0.85)
        image = np.array(image).astype(np.float32) / 255.0
        image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
        image = Image.fromarray((image * 255.0).astype(np.uint8))

        print_progress(40, "Running 3D reconstruction...")

        # Generate 3D model
        with torch.no_grad():
            scene_codes = model([image], device=device)

        print_progress(60, "Extracting mesh...")

        # Extract mesh
        meshes = model.extract_mesh(scene_codes, has_vertex_color=False, resolution=256)

        print_progress(75, "Baking texture...")

        # Setup output paths
        output_dir.mkdir(exist_ok=True)
        mesh_path = output_dir / "mesh.glb"
        texture_path = output_dir / "texture.png"

        # Bake texture and export
        bake_output = bake_texture(meshes[0], model, scene_codes[0], texture_resolution)

        print_progress(90, "Exporting GLB...")

        # Create temp OBJ first
        temp_obj_path = str(mesh_path).replace('.glb', '_temp.obj')
        xatlas.export(
            temp_obj_path,
            meshes[0].vertices[bake_output["vmapping"]],
            bake_output["indices"],
            bake_output["uvs"],
            meshes[0].vertex_normals[bake_output["vmapping"]]
        )

        # Save texture
        texture_img = Image.fromarray((bake_output["colors"] * 255.0).astype(np.uint8)).transpose(Image.FLIP_TOP_BOTTOM)
        texture_img.save(texture_path)

        # Convert OBJ to GLB with texture
        mesh_obj = trimesh.load(temp_obj_path)
        material = trimesh.visual.texture.SimpleMaterial(image=texture_img)
        if hasattr(mesh_obj.visual, 'uv') and mesh_obj.visual.uv is not None:
            color_visuals = trimesh.visual.TextureVisuals(uv=mesh_obj.visual.uv, material=material)
            mesh_obj.visual = color_visuals

        mesh_obj.export(str(mesh_path), file_type='glb')

        # Clean up temp file
        os.remove(temp_obj_path)

        print_progress(100, "Completed successfully!", "completed")

    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()