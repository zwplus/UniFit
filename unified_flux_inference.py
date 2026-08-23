import argparse
from typing import List, Optional, Union
import copy
import json
import logging
log = logging.getLogger(__name__)
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'False'

import torch
torch.set_float32_matmul_precision('high')

import torchvision
from pytorch_lightning import seed_everything
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
)

from qwen2_vl.modeling_qwen2_vl import Qwen2VLPartCasual
from flux import FluxQwenVLPipeline,FluxTransformer2DModel
from flux.pose_net import PoseNet
from utils import Qwen2Connector
from qwen2_vl.processing_qwen2_vl import TryonQwen2VLProcessor
from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from tokenizers import AddedToken

seed_everything(42)

LEARN_QUERY_TOKEN = "<|learn_query_pad|>"
DEFAULT_HEIGHT = 1024
DEFAULT_WIDTH = 768
QWEN_IMAGE_HEIGHT = 756
QWEN_IMAGE_WIDTH = 504
QWEN_LEARN_QUERY_GRID_THW = (1, 54, 36)
SINGLE_CLOTH_TASKS = {"tryon", "model-free tryon", "model-to-model tryon"}
MULTI_CLOTH_TASKS = {"multi-view tryon", "multi-cloth tryon"}


def init_qwenvl_processor(qwenvl_base_path, ckpt_path):
    """Load the standard Qwen2-VL processor and register UniFit's query token."""
    print(f"Loading standard Qwen2VL processor from: {qwenvl_base_path}")
    processor = TryonQwen2VLProcessor.from_pretrained(qwenvl_base_path)

    processor.tokenizer.add_tokens(
        [
            AddedToken(
                LEARN_QUERY_TOKEN,
                special=True,
                normalized=False,
                lstrip=False,
                rstrip=False,
            )
        ],
        special_tokens=True,
    )

    learn_query_id = processor.tokenizer.convert_tokens_to_ids(LEARN_QUERY_TOKEN)
    qwenvl_config_path = os.path.join(ckpt_path, "qwenvl", "config.json")
    with open(qwenvl_config_path, "r", encoding="utf-8") as f:
        qwenvl_config = json.load(f)

    expected_learn_query_id = qwenvl_config["learn_query_id"]
    expected_vocab_size = qwenvl_config["vocab_size"]
    if learn_query_id != expected_learn_query_id:
        raise ValueError(
            f"Qwen2VL tokenizer assigned {LEARN_QUERY_TOKEN} to token ID {learn_query_id}, "
            f"but the UniFit checkpoint expects {expected_learn_query_id}. "
            "Please use the same standard Qwen2-VL base tokenizer used by UniFit."
        )
    if len(processor.tokenizer) != expected_vocab_size:
        raise ValueError(
            f"Qwen2VL tokenizer size is {len(processor.tokenizer)} after adding {LEARN_QUERY_TOKEN}, "
            f"but the UniFit checkpoint expects {expected_vocab_size}."
        )

    print(
        f"Registered {LEARN_QUERY_TOKEN} as token ID {learn_query_id}; "
        f"tokenizer size: {len(processor.tokenizer)}"
    )
    return processor


def normalize_cloth_paths(task_type, cloth_paths):
    """Select the number of clothing images required by the task."""
    paths = list(cloth_paths or [])

    if task_type == "cloth restruct":
        if paths:
            print("Ignoring --cloth_paths for cloth restruct task.")
        return []

    required = 2 if task_type in MULTI_CLOTH_TASKS else 1
    if len(paths) < required:
        if required == 1:
            raise ValueError(f"{task_type} task requires at least one --cloth_paths entry")
        raise ValueError(f"{task_type} task requires at least two --cloth_paths entries")

    selected = paths[:required]
    if len(paths) > required:
        print(f"Using the first {required} --cloth_paths entry/entries for {task_type}.")
    return selected


def validate_output_size(height, width):
    """Validate dimensions supported by the VAE/Flux latent packing path."""
    if height <= 0 or width <= 0:
        raise ValueError("--height and --width must be positive integers")
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError("--height and --width must both be divisible by 16")


def init_pipeline(flux_path='', ckpt_path='',qwenvl_image_height=756,qwenvl_image_width=504,qwenvl_channels=1536):
    """
    Initialize the Flux pipeline with all required models for single tryon
    """
    print("Initializing Flux pipeline...")

    # Load Qwen2VL model
    print("Loading Qwen2VL model...")
    qwenvl = Qwen2VLPartCasual.from_pretrained(f"{ckpt_path}/qwenvl")
    qwenvl = qwenvl.requires_grad_(False).to("cuda").to(torch.bfloat16)

    # Load learnable queries
    print("Loading learnable queries...")
    # 设置learnable query的shape,这里learn_query的shape为一张756*504图片输入qwen2-vl后对应的token数量
    # 756/14/2 = 27, 504/14/2 = 18, 27*18 = 486
    # 然后每个token的维度为1536
    qwenvl_image_height = qwenvl_image_height // 14
    qwenvl_image_width = qwenvl_image_width // 14
    qwenvl_learn_query = torch.nn.Parameter(torch.randn(1,int(qwenvl_image_height*qwenvl_image_width//4),qwenvl_channels))
    qwenvl_learn_query.data = load_file(f'{ckpt_path}/qwenvl_learn_query/diffusion_pytorch_model.safetensors')['learnable_queries']
    qwenvl_learn_query = qwenvl_learn_query.to("cuda").to(torch.bfloat16)

    # Load Qwen2VL connector
    print("Loading Qwen2VL connector...")
    qwenvl_connector = Qwen2Connector(input_dim=1536,output_dim=4096)
    qwenvl_connector.load_state_dict(load_file(f'{ckpt_path}/qwenvl_connector/diffusion_pytorch_model.safetensors'))
    qwenvl_connector = qwenvl_connector.requires_grad_(False).to("cuda").to(torch.bfloat16)

    # Load Qwen2VL pool connector
    print("Loading Qwen2VL pool connector...")
    qwenvl_pool_connector = Qwen2Connector(input_dim=1536,output_dim=768)
    qwenvl_pool_connector.load_state_dict(load_file(f'{ckpt_path}/qwenvl_pool_connector/diffusion_pytorch_model.safetensors'))
    qwenvl_pool_connector = qwenvl_pool_connector.requires_grad_(False).to("cuda").to(torch.bfloat16)

    # Load noise scheduler
    print("Loading noise scheduler...")
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(flux_path, subfolder="scheduler")

    # Load VAE
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(flux_path,subfolder="vae",)
    vae.requires_grad_(False).to(torch.bfloat16).to("cuda")

    # Load pose network
    print("Loading pose network...")
    pose_net = PoseNet(in_channels=64,num_layers=1,attention_head_dim=128,num_attention_heads=24)
    pose_net.load_state_dict(load_file(f"{ckpt_path}/pose_net/diffusion_pytorch_model.safetensors"))
    pose_net = pose_net.requires_grad_(False).to(torch.bfloat16).to("cuda")

    # Load transformer with LoRA
    print("Loading transformer with LoRA...")
    transformer = FluxTransformer2DModel.from_pretrained(flux_path,subfolder="transformer").to(torch.bfloat16).to("cuda")
    target_modules = '''(.*(?<!single_)transformer_blocks\\.[0-9]+\\.to_add_out|.*(?<!single_)transformer_blocks\\.[0-9]+\\.attn.to_k|.*(?<!single_)transformer_blocks\\.[0-9]+\\.attn.to_q|.*(?<!single_)transformer_blocks\\.[0-9]+\\.attn.to_v|.*(?<!single_)transformer_blocks\\.[0-9]+\\.attn.add_k_proj|.*(?<!single_)transformer_blocks\\.[0-9]+\\.attn.add_q_proj|.*(?<!single_)transformer_blocks\\.[0-9]+\\.attn.add_v_proj|.*single_transformer_blocks\\.[0-9]+\\.attn.to_k|.*single_transformer_blocks\\.[0-9]+\\.attn.to_q|.*single_transformer_blocks\\.[0-9]+\\.attn.to_v)'''
    transformer_lora_config = LoraConfig(
            r=128,
            lora_alpha=128,
            target_modules=target_modules,
    )
    transformer.add_adapter(transformer_lora_config)
    set_peft_model_state_dict(
            transformer,
            load_file(f"{ckpt_path}/transformer/diffusion_pytorch_model.safetensors"),
            adapter_name="default",
    )
    transformer.requires_grad_(False).to(torch.bfloat16)

    # Create pipeline
    print("Creating Flux pipeline...")
    pipeline = FluxQwenVLPipeline(
                scheduler=noise_scheduler,
                vae=vae,
                qwenvl = qwenvl,
                qwenvl_connector=qwenvl_connector,
                qwenvl_pool_connector=qwenvl_pool_connector,
                transformer = transformer,
                qwenvl_learn_query = qwenvl_learn_query,
                pose_net = pose_net,
                )

    print("Pipeline initialization completed!")
    return pipeline


def gen_message_for_qwenvl(prompt, model_path, cloth_paths=None, height=QWEN_IMAGE_HEIGHT,
                             width=QWEN_IMAGE_WIDTH, task_type='tryon'):
    """Generate the multimodal message consumed by the Qwen2-VL processor."""
    cloth_paths = list(cloth_paths or [])
    cloth_path = cloth_paths[0] if cloth_paths else ''

    if task_type == 'tryon':
        instruct_template = 'Tryon. ' + prompt
    elif task_type == 'cloth restruct':
        instruct_template = 'Garment Restruction. ' + prompt
    elif task_type == 'model-free tryon':
        instruct_template = 'Model-free Tryon. ' + prompt
    elif task_type == 'model-to-model tryon':
        instruct_template = 'Model2Model Tryon. ' + prompt
    elif task_type == 'multi-view tryon':
        instruct_template = 'Multi View Tryon. ' + prompt
    elif task_type == 'multi-cloth tryon':
        instruct_template = 'Multi Cloth Tryon. ' + prompt
    else:
        raise ValueError(f"Invalid task type: {task_type}")

    if task_type in SINGLE_CLOTH_TASKS and not cloth_path:
        raise ValueError(f"{task_type} task requires at least one clothing path")
    if task_type in MULTI_CLOTH_TASKS and len(cloth_paths) < 2:
        raise ValueError(f"{task_type} task requires at least two clothing paths")

    if task_type == 'tryon':
        messages = [{"role": "user", "content": []}]
        messages[0]['content'].append({"type": "text", "text": "The clothing:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": "The reference model image: "})
        messages[0]['content'].append({
            "type": "image", "image": model_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": instruct_template})

    elif task_type == 'cloth restruct':
        messages = [{"role": "user", "content": []}]
        messages[0]['content'].append({"type": "text", "text": "The reference model image: "})
        messages[0]['content'].append({
            "type": "image", "image": model_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": instruct_template})

    elif task_type == 'model-free tryon':
        messages = [{"role": "user", "content": []}]
        messages[0]['content'].append({"type": "text", "text": " The reference clothing:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": instruct_template})

    elif task_type == 'model-to-model tryon':
        messages = [{"role": "user", "content": []}]
        messages[0]['content'].append({"type": "text", "text": "The garment model image:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": "The source model image:"})
        messages[0]['content'].append({
            "type": "image", "image": model_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": instruct_template})

    elif task_type == 'multi-view tryon':
        messages = [{"role": "user", "content": []}]
        messages[0]['content'].append({"type": "text", "text": "The front view of the cloth:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_paths[0],
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": "The back view of the cloth:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_paths[1],
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": "The reference model image:"})
        messages[0]['content'].append({
            "type": "image", "image": model_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": instruct_template})

    elif task_type == 'multi-cloth tryon':
        messages = [{"role": "user", "content": []}]
        messages[0]['content'].append({"type": "text", "text": "The upper body clothing:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_paths[0],
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": "The lower body clothing:"})
        messages[0]['content'].append({
            "type": "image", "image": cloth_paths[1],
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": "The reference model image: "})
        messages[0]['content'].append({
            "type": "image", "image": model_path,
            "resized_height": height, "resized_width": width,
        })
        messages[0]['content'].append({"type": "text", "text": instruct_template})

    return messages


def image_process(qwenvl_processor, prompt, model_path, cloth_paths, pose_path,
                  task_type='tryon', height=DEFAULT_HEIGHT, width=DEFAULT_WIDTH,
                  qwenvl_image_height=QWEN_IMAGE_HEIGHT, qwenvl_image_width=QWEN_IMAGE_WIDTH):
    """Process input images and prepare tensors for Flux and Qwen2-VL."""
    cloth_paths = list(cloth_paths or [])
    vae_processor = VaeImageProcessor(vae_scale_factor=8)

    if model_path:
        id_name = os.path.splitext(os.path.basename(model_path))[0]
    elif cloth_paths:
        id_name = os.path.splitext(os.path.basename(cloth_paths[0]))[0]
    else:
        raise ValueError(f"{task_type} task requires an input image")
    save_subdir = os.path.join(task_type, id_name)

    model_image = Image.open(model_path).convert('RGB') if model_path else None
    cloth_image_list = [Image.open(path).convert('RGB') for path in cloth_paths]
    cloth_image = cloth_image_list[0] if cloth_image_list else None
    pose_image = Image.open(pose_path).convert('RGB') if pose_path else None

    qwen_height, qwen_width = qwenvl_image_height, qwenvl_image_width
    if task_type in {'model-free tryon', 'model-to-model tryon'}:
        qwen_height, qwen_width = 768, 504
    elif task_type in MULTI_CLOTH_TASKS:
        qwen_height, qwen_width = 768, 512

    qwenvl_message = gen_message_for_qwenvl(
        prompt, model_path, cloth_paths, height=qwen_height, width=qwen_width, task_type=task_type
    )
    aug_images = {
        'tryon': [cloth_image, model_image],
        'cloth restruct': [model_image],
        'model-free tryon': [cloth_image],
        'model-to-model tryon': [cloth_image, model_image],
        'multi-view tryon': [*cloth_image_list[:2], model_image],
        'multi-cloth tryon': [*cloth_image_list[:2], model_image],
    }[task_type]
    max_length = 1600 if task_type in {'cloth restruct', 'model-free tryon'} else 2500
    qwenvl_inputs = qwenvl_processor(
        qwenvl_message,
        aug_image_list=aug_images,
        padding='max_length',
        return_tensors='pt',
        max_length=max_length,
        learn_query_grid_thw=torch.tensor(QWEN_LEARN_QUERY_GRID_THW),
    )

    model_input = vae_processor.preprocess(model_image, height=height, width=width) if model_image is not None else None
    cloth_input_list = [vae_processor.preprocess(image, height=height, width=width) for image in cloth_image_list]
    cloth_input = cloth_input_list[0] if cloth_input_list else None
    pose_input = vae_processor.preprocess(pose_image, height=height, width=width) if pose_image is not None else None

    qwenvl_inputs = {
        'input_ids': qwenvl_inputs['text_inputs']['input_ids'].cuda(),
        'attention_mask': qwenvl_inputs['text_inputs']['attention_mask'].cuda(),
        'pixel_values': qwenvl_inputs['image_inputs']['pixel_values'].squeeze(dim=0).cuda().to(torch.bfloat16),
        'image_grid_thw': qwenvl_inputs['image_inputs']['image_grid_thw'].squeeze(dim=0).cuda(),
    }

    model_input = model_input.cuda().to(torch.bfloat16) if model_input is not None else None
    cloth_input_list = [image.cuda().to(torch.bfloat16) for image in cloth_input_list]
    cloth_input = cloth_input.cuda().to(torch.bfloat16) if cloth_input is not None else None
    pose_input = pose_input.cuda().to(torch.bfloat16) if pose_input is not None else None

    return model_input, cloth_input, cloth_input_list, pose_input, qwenvl_inputs, save_subdir


def run_inference(args):
    """Run one UniFit inference job."""
    validate_output_size(args.height, args.width)

    if args.task_type in {'tryon', 'model-to-model tryon', 'multi-view tryon', 'multi-cloth tryon'} and not args.model_path:
        raise ValueError(f"{args.task_type} task requires model_path")
    if args.task_type == 'cloth restruct' and not args.model_path:
        raise ValueError("cloth restruct task requires model_path")

    cloth_paths = normalize_cloth_paths(args.task_type, args.cloth_paths)
    qwenvl_processor = init_qwenvl_processor(args.qwenvl_base_path, args.ckpt_path)
    model_input, cloth_input, cloth_input_list, pose_input, qwenvl_inputs, save_subdir = image_process(
        qwenvl_processor, args.prompt, args.model_path, cloth_paths, args.pose_path,
        args.task_type, height=args.height, width=args.width,
    )

    print("Input shape information:")
    print(f"input_ids: {qwenvl_inputs['input_ids'].shape}")
    print(f"attention_mask: {qwenvl_inputs['attention_mask'].shape}")
    print(f"pixel_values: {qwenvl_inputs['pixel_values'].shape}")
    print(f"image_grid_thw: {qwenvl_inputs['image_grid_thw'].shape}")

    pipeline = init_pipeline(flux_path=args.flux_path, ckpt_path=args.ckpt_path)
    os.makedirs(os.path.join(args.output_dir, save_subdir), exist_ok=True)

    init_image = torch.zeros((1, 3, args.height, args.width), dtype=torch.bfloat16, device=torch.device('cuda'))
    init_mask = torch.ones((1, 3, args.height, args.width), dtype=torch.bfloat16, device=torch.device('cuda'))

    if args.task_type == 'tryon':
        condition_images = [cloth_input, model_input]
    elif args.task_type == 'cloth restruct':
        condition_images = [model_input]
    elif args.task_type == 'model-free tryon':
        condition_images = [cloth_input]
    elif args.task_type == 'model-to-model tryon':
        condition_images = [cloth_input, model_input]
    else:
        condition_images = [*cloth_input_list, model_input]

    with torch.no_grad():
        output, _ = pipeline(
            qwenvl_input=qwenvl_inputs,
            image=init_image,
            mask_image=init_mask,
            condition_images=condition_images,
            pose_image=pose_input,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            output_type='normal_image',
            device=torch.device('cuda'),
            task_type=args.task_type,
        )

    output = torch.clamp((output + 1) / 2, 0, 1)
    output = torchvision.transforms.ToPILImage()(output[0].to(torch.float32))
    output_path = os.path.join(args.output_dir, save_subdir, 'output.png')
    output.save(output_path)
    print(f"Inference completed, result saved to: {output_path}")


def parse_arguments():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Unified Flux Inference Tool - Supports All 6 Task Types')

    # Required arguments
    parser.add_argument('--task_type', type=str, required=True,
                       choices=['tryon', 'cloth restruct', 'model-free tryon', 'model-to-model tryon', 'multi-view tryon', 'multi-cloth tryon'],
                       help='Task type')
    parser.add_argument('--prompt', type=str, required=True,
                       help='Prompt text')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')

    # Optional arguments (depending on task type)
    parser.add_argument('--model_path', type=str, default='',
                       help='Model image path')
    parser.add_argument('--cloth_paths', type=str, nargs='+', default=None,
                       help='Clothing image paths; single-clothing tasks use the first, multi-clothing tasks use the first two')
    parser.add_argument('--pose_path', type=str, default='',
                       help='Pose image path')

    # Model path arguments
    parser.add_argument('--flux_path', type=str,
                       default='./ckpt/FLUX',
                       help='Flux model path')
    parser.add_argument('--ckpt_path', type=str,
                       default='./ckpt/UniFit',
                       help='Checkpoint path')
    parser.add_argument('--qwenvl_base_path', type=str,
                       default='./ckpt/Qwen2-VL-2B-Instruct',
                       help='Standard Qwen2-VL-2B-Instruct model ID or local path used to load the processor')

    # Inference parameters
    parser.add_argument('--height', type=int, default=DEFAULT_HEIGHT,
                       help='Output height in pixels (default: 1024)')
    parser.add_argument('--width', type=int, default=DEFAULT_WIDTH,
                       help='Output width in pixels (default: 768)')
    parser.add_argument('--guidance_scale', type=float, default=30.0,
                       help='Guidance scale')
    parser.add_argument('--num_inference_steps', type=int, default=30,
                       help='Number of inference steps')

    return parser.parse_args()


if __name__ == '__main__':
    run_inference(parse_arguments())
