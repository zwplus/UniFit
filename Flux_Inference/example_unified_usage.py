#!/usr/bin/env python3
"""
Unified Flux Inference Tool Usage Examples - All 6 Task Types
"""

import subprocess
import sys

def run_tryon_example():
    """Tryon task example"""
    print("=== Tryon Task Example ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "tryon",
        "--prompt", "Please use the light grey marl long-sleeved t-shirt to replace the light grey short-sleeved t-shirt the model is currently wearing.",
        "--model_path", "anonymous/dataset/HR-VITON/test/image/09085_00.jpg",
        "--cloth_path", "anonymous/dataset/HR-VITON/test/cloth/11916_00.jpg",
        "--pose_path", "anonymous/dataset/HR-VITON/test/dwpose/09085_00.jpg",
        "--output_dir", "anonymous/flux_qwenvl_fill_v2/output",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "/Anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("Command:", " ".join(cmd))
    # subprocess.run(cmd)

def run_cloth_restruct_example():
    """Cloth reconstruction task example"""
    print("\n=== Cloth Reconstruction Task Example ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "cloth restruct",
        "--prompt", "Please reconstruct the high-waisted, floral-printed shorts worn by the model.",
        "--model_path", "anonymous/dataset/DressCode/dresscode_test/image/050434_0.jpg",
        "--output_dir", "anonymous/flux_qwenvl_fill_v2/output",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "/Anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("Command:", " ".join(cmd))
    # subprocess.run(cmd)

def run_model_free_tryon_example():
    """Model-free tryon task example"""
    print("\n=== Model-free Tryon Task Example ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "model-free tryon",
        "--prompt", "A young woman with shoulder length brunette hair, wearing hoop earrings, is wearing a white t-shirt with a Rolling Stones tongue graphic and blue denim jeans.",
        "--cloth_path", "anonymous/dataset/HR-VITON/test/cloth/04450_00.jpg",
        "--output_dir", "anonymous/flux_qwenvl_fill_v2/output",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "/Anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("Command:", " ".join(cmd))
    # subprocess.run(cmd)

def run_model_to_model_tryon_example():
    """Model-to-model tryon task example"""
    print("\n=== Model-to-model Tryon Task Example ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "model-to-model tryon",
        "--prompt", "Please use the pink and white with deep red floral print midi-length dress from the garment model image to replace the long-sleeved navy top and black midi skirt on the source model.",
        "--model_path", "anonymous/dataset/Model2Model/DressCode/dresses/images/053787_0.jpg",
        "--cloth_path", "anonymous/dataset/Model2Model/DressCode/dresses/cloth/052055_0.jpg",
        "--pose_path", "anonymous/dataset/Model2Model/DressCode/dresses/dwpose/053787_0.jpg",
        "--output_dir", "anonymous/flux_qwenvl_fill_v2/output",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "/Anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("Command:", " ".join(cmd))
    # subprocess.run(cmd)

def run_multi_view_tryon_example():
    """Multi-view tryon task example"""
    print("\n=== Multi-view Tryon Task Example ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "multi-view tryon",
        "--prompt", "Please use the light blue and white striped button-down shirt to replace the white hooded sweatshirt the model is currently wearing.",
        "--model_path", "anonymous/dataset/MVG/test/image_ori/00918_3/01275.jpg",
        "--cloth_paths", "anonymous/dataset/MVG/test/cloth_bbox/00085_3/00000.jpg", "anonymous/dataset/MVG/test/cloth_bbox/00085_3/00104.jpg",
        "--pose_path", "anonymous/dataset/MVG/test/dwpose/00918_3/01275.jpg",
        "--output_dir", "anonymous/flux_qwenvl_fill_v2/output",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("Command:", " ".join(cmd))
    # subprocess.run(cmd)

def run_multi_cloth_tryon_example():
    """Multi-cloth tryon task example"""
    print("\n=== Multi-cloth Tryon Task Example ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "multi-cloth tryon",
        "--prompt", "Please use the white tank top with a rainbow stripe across the chest and black 'Wrangler' text above the stripe to replace the green ribbed short-sleeved top the model is currently wearing.",
        "--model_path", "anonymous/dataset/HR-VITON/test/image/00714_00.jpg",
        "--cloth_paths", "anonymous/dataset/HR-VITON/test/cloth/10371_00.jpg", "anonymous/dataset/HR-VITON/test/cloth/10371_00.jpg",
        "--pose_path", "anonymous/dataset/HR-VITON/test/dwpose/00714_00.jpg",
        "--output_dir", "anonymous/Flux_Inference/example_unified_usage.py",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("Command:", " ".join(cmd))
    # subprocess.run(cmd)

def run_custom_example():
    """Custom example with different parameters"""
    print("\n=== Custom Example with Different Parameters ===")
    cmd = [
        sys.executable, "unified_flux_inference.py",
        "--task_type", "tryon",
        "--prompt", "Please try on this red dress on the model.",
        "--model_path", "/path/to/your/model.jpg",
        "--cloth_path", "/path/to/your/cloth.jpg",
        "--pose_path", "/path/to/your/pose.jpg",
        "--output_dir", "/path/to/output",
        "--flux_path", "/path/to/flux/model",
        "--ckpt_path", "/path/to/checkpoint",
        "--qwenvl_processor_path", "/path/to/qwenvl/processor",
        "--guidance_scale", "30",
        "--num_inference_steps", "30"
    ]
    print("Command:", " ".join(cmd))
    print("Note: Update the paths according to your actual file locations")

def show_help():
    """Show help information"""
    print("\n=== Help Information ===")
    cmd = [sys.executable, "unified_flux_inference.py", "--help"]
    subprocess.run(cmd)

def show_parameter_requirements():
    """Show parameter requirements for each task type"""
    print("\n=== Parameter Requirements ===")
    print("1. Tryon Task:")
    print("   Required: --task_type, --prompt, --output_dir, --model_path, --cloth_path, --pose_path")
    print("   Optional: --flux_path, --ckpt_path, --qwenvl_processor_path, --guidance_scale, --num_inference_steps")
    print()
    print("2. Cloth Reconstruction Task:")
    print("   Required: --task_type, --prompt, --output_dir, --model_path")
    print("   Optional: --flux_path, --ckpt_path, --qwenvl_processor_path, --guidance_scale, --num_inference_steps")
    print()
    print("3. Model-free Tryon Task:")
    print("   Required: --task_type, --prompt, --output_dir, --cloth_path")
    print("   Optional: --flux_path, --ckpt_path, --qwenvl_processor_path, --guidance_scale, --num_inference_steps")
    print()
    print("4. Model-to-model Tryon Task:")
    print("   Required: --task_type, --prompt, --output_dir, --model_path, --cloth_path, --pose_path")
    print("   Optional: --flux_path, --ckpt_path, --qwenvl_processor_path, --guidance_scale, --num_inference_steps")
    print()
    print("5. Multi-view Tryon Task:")
    print("   Required: --task_type, --prompt, --output_dir, --model_path, --cloth_paths (2 paths), --pose_path")
    print("   Optional: --flux_path, --ckpt_path, --qwenvl_processor_path, --guidance_scale, --num_inference_steps")
    print("   Note: cloth_paths should include front and back views of the garment")
    print()
    print("6. Multi-cloth Tryon Task:")
    print("   Required: --task_type, --prompt, --output_dir, --model_path, --cloth_paths (2 paths), --pose_path")
    print("   Optional: --flux_path, --ckpt_path, --qwenvl_processor_path, --guidance_scale, --num_inference_steps")
    print("   Note: cloth_paths should include upper and lower body clothing")

def show_task_differences():
    """Show differences between task types"""
    print("\n=== Task Type Differences ===")
    print("Tryon:")
    print("- Standard try-on with single clothing image and model image")
    print("- Requires: model_path, cloth_path, pose_path")
    print()
    print("Cloth Reconstruction:")
    print("- Reconstructs clothing based on model image")
    print("- Requires: model_path only")
    print()
    print("Model-free Tryon:")
    print("- Try-on using only clothing image and text description")
    print("- Requires: cloth_path only")
    print()
    print("Model-to-model Tryon:")
    print("- Transfers clothing from one model to another")
    print("- Requires: model_path, cloth_path, pose_path")
    print()
    print("Multi-view Tryon:")
    print("- Uses front and back views of the same garment")
    print("- Requires: model_path, cloth_paths (2), pose_path")
    print("- Suitable for garments that look different from front and back")
    print()
    print("Multi-cloth Tryon:")
    print("- Uses separate upper and lower body clothing")
    print("- Requires: model_path, cloth_paths (2), pose_path")
    print("- Suitable for combining different pieces of clothing")

if __name__ == "__main__":
    print("Unified Flux Inference Tool Usage Examples - All 6 Task Types")
    print("=" * 80)
    
    # Show help information
    show_help()
    
    # Show parameter requirements
    show_parameter_requirements()
    
    # Show task differences
    show_task_differences()
    
    # Show various task type examples
    run_tryon_example()
    run_cloth_restruct_example()
    run_model_free_tryon_example()
    run_model_to_model_tryon_example()
    run_multi_view_tryon_example()
    run_multi_cloth_tryon_example()
    run_custom_example()
    
    print("\n" + "=" * 80)
    print("Notes:")
    print("1. Commands are commented out to prevent execution")
    print("2. Update file paths according to your actual file locations")
    print("3. Make sure all required dependencies are installed")
    print("4. Ensure sufficient GPU memory is available")
    print("5. The tool will automatically validate required parameters")
    print("6. For multi-view tryon: provide front and back views of the same garment")
    print("7. For multi-cloth tryon: provide separate upper and lower body clothing")
    print("8. This unified tool supports all 6 task types in a single script") 