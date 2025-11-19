import argparse
from typing import List, Optional, Union
import copy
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
from qwen2_vl.processing_qwen2_vl_wild import WildTryonQwen2VLProcessor
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

seed_everything(42)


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
    vae = AutoencoderKL.from_pretrained(flux_path,subfolder="vae",).to("cuda")
    vae.requires_grad_(False).to(torch.bfloat16)

    # Load pose network
    print("Loading pose network...")
    pose_net = PoseNet(in_channels=64,num_layers=1,attention_head_dim=128,num_attention_heads=24)
    pose_net.load_state_dict(load_file(f"{ckpt_path}/pose_net/diffusion_pytorch_model.safetensors"))
    pose_net = pose_net.requires_grad_(False).to("cuda").to(torch.bfloat16)

    # Load transformer with LoRA
    print("Loading transformer with LoRA...")
    transformer = FluxTransformer2DModel.from_pretrained(flux_path,subfolder="transformer",).to("cuda")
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


def gen_message_for_tryon(prompt, model_path, cloth_path, height=756, width=504):
    """
    Generate messages for Qwen2VL processor specifically for tryon task
    """
    instruct_template = 'Tryon. ' + prompt
    
    messages = [{"role": "user","content":[]}]
    text_1 = {"type": "text","text":  "The clothing:"}
    text_2 = {"type": "text","text": "The reference model image: "}
    
    messages[0]['content'].append(text_1)
    image_template={ "type": "image",
                    "image": cloth_path,
                    "resized_height": height,
                    "resized_width": width,}
    messages[0]['content'].append(image_template)
    
    messages[0]['content'].append(text_2)
    image_template={ "type": "image",
                    "image": model_path,
                    "resized_height": height,
                    "resized_width": width,}
    messages[0]['content'].append(image_template)

    text_3 = {"type": "text","text": instruct_template}
    messages[0]['content'].append(text_3)
    
    return messages


def process_tryon_images(qwenvl_processor, prompt, model_path, cloth_path, pose_path, height=1024, width=768):
    """
    Process input images specifically for tryon task
    """
    print("Processing input images...")
    
    vae_processor = VaeImageProcessor(vae_scale_factor=8)

    # Generate save directory name
    id_name = model_path.split('/')[-1].split('.')[0]
    save_subdir = os.path.join("tryon", id_name)

    # Load images
    print(f"Loading model image: {model_path}")
    model_image = Image.open(model_path).convert('RGB')
    
    print(f"Loading cloth image: {cloth_path}")
    cloth_image = Image.open(cloth_path).convert('RGB')
    
    pose_image = None
    if pose_path and len(pose_path) > 0:
        print(f"Loading pose image: {pose_path}")
        pose_image = Image.open(pose_path).convert('RGB')
    
    # Generate Qwen2VL message
    print("Generating Qwen2VL message...")
    qwenvl_message = gen_message_for_tryon(prompt, model_path, cloth_path, height=768, width=504)
    qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[cloth_image, model_image], padding='max_length',
                                    return_tensors="pt", max_length=2500,
                                    learn_query_grid_thw=torch.tensor([1,54,36]))
    
    # Preprocess images for VAE
    print("Preprocessing images for VAE...")
    model_input = vae_processor.preprocess(model_image, height=height, width=width)
    cloth_input = vae_processor.preprocess(cloth_image, height=height, width=width)
    pose_input = vae_processor.preprocess(pose_image, height=height, width=width) if pose_image is not None else None

    # Move to GPU and set data type
    print("Moving data to GPU...")
    qwenvl_inputs = {
        'input_ids': qwenvl_inputs['text_inputs']['input_ids'].cuda(),
        'attention_mask': qwenvl_inputs['text_inputs']['attention_mask'].cuda(),
        'pixel_values': qwenvl_inputs['image_inputs']['pixel_values'].squeeze(dim=0).cuda().to(torch.bfloat16),
        'image_grid_thw': qwenvl_inputs['image_inputs']['image_grid_thw'].squeeze(dim=0).cuda()
    }

    model_input = model_input.cuda().to(torch.bfloat16)
    cloth_input = cloth_input.cuda().to(torch.bfloat16)
    pose_input = pose_input.cuda().to(torch.bfloat16) if pose_input is not None else None

    print("Image processing completed!")
    return model_input, cloth_input, pose_input, qwenvl_inputs, save_subdir


def run_tryon_inference(args):
    """
    Main function to execute single tryon inference
    """
    print("=" * 60)
    print("Starting Single Tryon Inference")
    print("=" * 60)
    
    # Validate required parameters
    if not args.model_path:
        raise ValueError("model_path is required for tryon task")
    if not args.cloth_path:
        raise ValueError("cloth_path is required for tryon task")
    if not args.pose_path:
        print("Warning: pose_path not provided, proceeding without pose information")
    
    # Set image dimensions for tryon
    height, width = 1024, 768
    print(f"Using image dimensions: {width}x{height}")

    # Initialize Qwen2VL processor
    print(f"Loading Qwen2VL processor from: {args.qwenvl_processor_path}")
    qwenvl_processor = WildTryonQwen2VLProcessor.from_pretrained(args.qwenvl_processor_path)
    
    # Process image inputs
    model_input, cloth_input, pose_input, qwenvl_inputs, save_subdir = process_tryon_images(
        qwenvl_processor, args.prompt, args.model_path, args.cloth_path, args.pose_path, 
        height=height, width=width
    )

    # Print input information
    print(f"\nInput shape information:")
    print(f"input_ids: {qwenvl_inputs['input_ids'].shape}")
    print(f"attention_mask: {qwenvl_inputs['attention_mask'].shape}")
    print(f"pixel_values: {qwenvl_inputs['pixel_values'].shape}")
    print(f"image_grid_thw: {qwenvl_inputs['image_grid_thw'].shape}")
    print(f"model_input: {model_input.shape}")
    print(f"cloth_input: {cloth_input.shape}")
    if pose_input is not None:
        print(f"pose_input: {pose_input.shape}")

    # Initialize pipeline
    pipeline = init_pipeline(
        flux_path=args.flux_path,
        ckpt_path=args.ckpt_path
    )

    # Create output directory
    output_path = os.path.join(args.output_dir, save_subdir)
    os.makedirs(output_path, exist_ok=True)
    print(f"Output directory created: {output_path}")
    
    # Initialize image and mask
    init_image = torch.zeros((1, 3, height, width), dtype=torch.bfloat16, device=torch.device('cuda'))
    init_mask = torch.ones((1, 3, height, width), dtype=torch.bfloat16, device=torch.device('cuda'))

    # Prepare condition images for tryon
    condition_images = [cloth_input, model_input]

    # Execute inference
    print(f"\nStarting inference with {args.num_inference_steps} steps...")
    print(f"Guidance scale: {args.guidance_scale}")
    
    with torch.no_grad():
        output, gen_cond_images_list = pipeline(
            qwenvl_input=qwenvl_inputs,
            image=init_image,
            mask_image=init_mask,
            condition_images=condition_images,
            pose_image=pose_input,
            guidance_scale=args.guidance_scale,
            height=height,
            width=width,
            num_inference_steps=args.num_inference_steps,
            output_type="normal_image",
            device=torch.device('cuda'),
            task_type='tryon',
        )
    
    # Save results
    print("Processing and saving results...")
    output = torch.clamp((output + 1) / 2, 0, 1)
    output = torchvision.transforms.ToPILImage()(output[0].to(torch.float32))
    output_path = os.path.join(args.output_dir, save_subdir, 'output.png')
    output.save(output_path)
    
    print(f"Inference completed successfully!")
    print(f"Result saved to: {output_path}")
    print("=" * 60)


def parse_arguments():
    """
    Parse command line arguments for single tryon inference
    """
    parser = argparse.ArgumentParser(description='Single Tryon Inference Tool - Flux Model')
    
    # Required arguments
    parser.add_argument('--prompt', type=str, required=True,
                       help='Prompt text describing the tryon task')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Model image path')
    parser.add_argument('--cloth_path', type=str, required=True,
                       help='Clothing image path')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')
    
    # Optional arguments
    parser.add_argument('--pose_path', type=str, default='',
                       help='Pose image path (optional)')
    
    # Model path arguments
    parser.add_argument('--flux_path', type=str, 
                       default='Anonymous/dataset/precess/ckpt/flux_fill',
                       help='Flux model path')
    parser.add_argument('--ckpt_path', type=str,
                       default='Anonymous',
                       help='Checkpoint path')
    parser.add_argument('--qwenvl_processor_path', type=str,
                       default='Anonymous',
                       help='Qwen2VL processor path')
    
    # Inference parameters
    parser.add_argument('--guidance_scale', type=float, default=30.0,
                       help='Guidance scale (default: 30.0)')
    parser.add_argument('--num_inference_steps', type=int, default=30,
                       help='Number of inference steps (default: 30)')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    run_tryon_inference(args) 