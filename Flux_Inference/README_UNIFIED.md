# Unified Flux Inference Tool

A comprehensive virtual try-on inference tool based on the Flux model, supporting all 6 task types in a single unified script.

## Features

This unified tool supports all 6 virtual try-on task types:

- **Tryon Task**: Standard try-on with single clothing image and model image
- **Cloth Reconstruction**: Reconstruct clothing based on human model
- **Model-free Tryon**: Try-on using only clothing images and text description
- **Model-to-model Tryon**: Transfer clothing from one model to another
- **Multi-view Tryon**: Try-on using front and back views of the same garment
- **Multi-cloth Tryon**: Try-on using separate upper and lower body clothing

## Installation

Ensure the following dependencies are installed:
```bash
pip install torch torchvision diffusers transformers safetensors peft pytorch-lightning
```

## Usage

### Basic Syntax

```bash
python unified_flux_inference.py --task_type <task_type> --prompt <prompt> --output_dir <output_dir> [other_parameters]
```

### Required Parameters

- `--task_type`: Task type, options: `tryon`, `cloth restruct`, `model-free tryon`, `model-to-model tryon`, `multi-view tryon`, `multi-cloth tryon`
- `--prompt`: Prompt text describing the task to be executed
- `--output_dir`: Output directory path

### Optional Parameters

- `--model_path`: Model image path (required for most tasks)
- `--cloth_path`: Clothing image path (for single clothing tasks)
- `--cloth_paths`: List of clothing image paths (for multi-view/multi-cloth tasks)
- `--pose_path`: Pose image path (optional, required for some tasks)
- `--flux_path`: Flux model path 
- `--ckpt_path`: Checkpoint path 
- `--qwenvl_processor_path`: Qwen2VL processor path 
- `--guidance_scale`: Guidance scale (default: 30.0)
- `--num_inference_steps`: Number of inference steps (default: 30)

## Task Types and Requirements

### 1. Tryon Task
**Purpose**: Standard try-on with single clothing image and model image
**Required Parameters**:
- `--model_path`: Model image path
- `--cloth_path`: Clothing image path
- `--pose_path`: Pose image path

**Example**:
```bash
python unified_flux_inference.py \
    --task_type tryon \
    --prompt "Please use the light grey marl long-sleeved t-shirt to replace the light grey short-sleeved t-shirt the model is currently wearing." \
    --model_path /path/to/model/image.jpg \
    --cloth_path /path/to/cloth/image.jpg \
    --pose_path /path/to/pose/image.jpg \
    --output_dir /path/to/output
```

### 2. Cloth Reconstruction Task
**Purpose**: Reconstruct clothing based on model image
**Required Parameters**:
- `--model_path`: Model image path

**Example**:
```bash
python unified_flux_inference.py \
    --task_type "cloth restruct" \
    --prompt "Please reconstruct the high-waisted, floral-printed shorts worn by the model." \
    --model_path /path/to/model/image.jpg \
    --output_dir /path/to/output
```

### 3. Model-free Tryon Task
**Purpose**: Try-on using only clothing image and text description
**Required Parameters**:
- `--cloth_path`: Clothing image path

**Example**:
```bash
python unified_flux_inference.py \
    --task_type "model-free tryon" \
    --prompt "A young woman with shoulder length brunette hair, wearing hoop earrings, is wearing a white t-shirt with a Rolling Stones tongue graphic and blue denim jeans." \
    --cloth_path /path/to/cloth/image.jpg \
    --output_dir /path/to/output
```

### 4. Model-to-model Tryon Task
**Purpose**: Transfer clothing from one model to another
**Required Parameters**:
- `--model_path`: Source model image path
- `--cloth_path`: Garment model image path
- `--pose_path`: Pose image path

**Example**:
```bash
python unified_flux_inference.py \
    --task_type "model-to-model tryon" \
    --prompt "Please use the pink and white with deep red floral print midi-length dress from the garment model image to replace the long-sleeved navy top and black midi skirt on the source model." \
    --model_path /path/to/source/model.jpg \
    --cloth_path /path/to/garment/model.jpg \
    --pose_path /path/to/pose/image.jpg \
    --output_dir /path/to/output
```

### 5. Multi-view Tryon Task
**Purpose**: Try-on using front and back views of the same garment
**Required Parameters**:
- `--model_path`: Model image path
- `--cloth_paths`: List of 2 clothing image paths (front and back views)
- `--pose_path`: Pose image path

**Example**:
```bash
python unified_flux_inference.py \
    --task_type "multi-view tryon" \
    --prompt "Please use the light blue and white striped button-down shirt to replace the white hooded sweatshirt the model is currently wearing." \
    --model_path /path/to/model/image.jpg \
    --cloth_paths /path/to/front/cloth.jpg /path/to/back/cloth.jpg \
    --pose_path /path/to/pose/image.jpg \
    --output_dir /path/to/output
```

### 6. Multi-cloth Tryon Task
**Purpose**: Try-on using separate upper and lower body clothing
**Required Parameters**:
- `--model_path`: Model image path
- `--cloth_paths`: List of 2 clothing image paths (upper and lower body)
- `--pose_path`: Pose image path

**Example**:
```bash
python unified_flux_inference.py \
    --task_type "multi-cloth tryon" \
    --prompt "Please use the white tank top with a rainbow stripe across the chest and black 'Wrangler' text above the stripe to replace the green ribbed short-sleeved top the model is currently wearing." \
    --model_path /path/to/model/image.jpg \
    --cloth_paths /path/to/upper/cloth.jpg /path/to/lower/cloth.jpg \
    --pose_path /path/to/pose/image.jpg \
    --output_dir /path/to/output
```

## Parameter Validation

The tool automatically validates parameter validity based on the selected task type:

- **Tryon Task** and **Model-to-model Tryon Task**: Require `model_path`, `cloth_path`, and `pose_path`
- **Cloth Reconstruction Task**: Requires `model_path` only
- **Model-free Tryon Task**: Requires `cloth_path` only
- **Multi-view Tryon Task**: Requires `model_path`, `cloth_paths` (2 paths: front and back), and `pose_path`
- **Multi-cloth Tryon Task**: Requires `model_path`, `cloth_paths` (2 paths: upper and lower), and `pose_path`

## Task Type Differences

### Single Clothing Tasks
- **Tryon**: Standard try-on with single clothing image and model image
- **Cloth Reconstruction**: Reconstructs clothing based on model image
- **Model-free Tryon**: Try-on using only clothing image and text description
- **Model-to-model Tryon**: Transfers clothing from one model to another

### Multi-clothing Tasks
- **Multi-view Tryon**: Uses front and back views of the same garment
  - Suitable for garments that look different from front and back
  - Example: shirts, dresses, jackets
- **Multi-cloth Tryon**: Uses separate upper and lower body clothing
  - Suitable for combining different pieces of clothing
  - Example: shirt + pants, top + skirt combinations

## Output

Inference results will be saved in the specified output directory with the following structure:
```
output_dir/
└── task_type/
    └── image_name/
        └── output.png
```

## View Help

```bash
python unified_flux_inference.py --help
```

## Run Example Script

View complete usage examples for all 6 task types:
```bash
python example_unified_usage.py
```

## Code Structure

The unified script contains the following main functions:

- `init_pipeline()`: Initialize the Flux pipeline with all required models
- `gen_message_for_qwenvl()`: Generate messages for Qwen2VL processor (supports all 6 task types)
- `image_process()`: Process input images and prepare them for inference
- `run_inference()`: Main inference function
- `parse_arguments()`: Parse command line arguments

## Important Notes

1. **Single Script**: All 6 task types are supported in a single unified script
2. **Automatic Validation**: The tool automatically validates required parameters based on task type
3. **Flexible Input**: Supports both single clothing (`--cloth_path`) and multiple clothing (`--cloth_paths`) inputs
4. **Image Dimensions**: Different task types automatically set appropriate image dimensions
5. **Error Handling**: Comprehensive error handling and parameter validation
6. **GPU Memory**: Ensure sufficient GPU memory is available for inference

## Error Handling

The tool includes comprehensive error handling mechanisms:
- Parameter validation based on task type
- File path checking
- Task type validation
- GPU memory checking
- Input format validation

If you encounter issues, check the error messages and ensure all required parameters are correctly provided for the selected task type.

## Dependencies

Key dependencies:
- torch
- torchvision
- diffusers
- transformers
- safetensors
- peft
- pytorch-lightning
- PIL (Pillow)

## Troubleshooting

Common issues and solutions:

1. **ModuleNotFoundError**: Install missing dependencies
2. **CUDA out of memory**: Reduce batch size or image resolution
3. **File not found**: Check file paths and permissions
4. **Invalid task type**: Use one of the 6 supported task types
5. **Missing required parameters**: Provide all required parameters for the selected task type
6. **Insufficient cloth paths**: Ensure you provide the correct number of clothing images for multi-view/multi-cloth tasks
7. **Parameter mismatch**: Use `--cloth_path` for single clothing tasks and `--cloth_paths` for multi-clothing tasks

## Migration from Separate Scripts

If you were previously using the separate scripts (`flux_inference.py` and `inference_for_multi_view_garment.py`), you can migrate to the unified script:

- Replace `python flux_inference.py` with `python unified_flux_inference.py`
- Replace `python inference_for_multi_view_garment.py` with `python unified_flux_inference.py`
- All parameters remain the same
- The unified script supports all task types that were previously split across two scripts 