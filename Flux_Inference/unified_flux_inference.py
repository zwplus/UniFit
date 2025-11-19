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
from qwen2_vl.processing_qwen2_vl import TryonQwen2VLProcessor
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


def gen_message_for_qwenvl(prompt, model_path, cloth_path, cloth_path_list=None, height=756, width=504, task_type='tryon'):
    """
    Generate messages for Qwen2VL processor
    """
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
    
    qwenvl_height = height
    qwenvl_width = width
    
    if task_type == 'tryon':
        messages = [{"role": "user","content":[]}]
        text_1 = {"type": "text","text":  "The clothing:"}
        text_2 = {"type": "text","text": "The reference model image: "}
        
        messages[0]['content'].append(text_1)
        image_template={ "type": "image",
                        "image": cloth_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)
        
        messages[0]['content'].append(text_2)
        image_template={ "type": "image",
                        "image": model_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)

        text_3 = {"type": "text","text": instruct_template}
        messages[0]['content'].append(text_3)
        
    elif task_type == 'cloth restruct':
        messages = [{"role": "user","content":[]}]
        text_1 = {"type": "text","text": "The reference model image: "}
        
        messages[0]['content'].append(text_1)
        image_template={ "type": "image",
                        "image": model_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)

        text_2 = {"type": "text","text": instruct_template}
        messages[0]['content'].append(text_2)
        
    elif task_type == 'model-free tryon':
        messages = [{"role": "user","content":[]}]
        text_1 = {"type": "text","text":  " The reference clothing:"}
        text_2 = {"type": "text","text": instruct_template}
        
        messages[0]['content'].append(text_1)
        image_template={ "type": "image",
                        "image": cloth_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)

        messages[0]['content'].append(text_2)
        
    elif task_type == 'model-to-model tryon':
        messages = [{"role": "user","content":[]}]
        text_1 = {"type": "text","text":  "The garment model image:"}
        text_2 = {"type": "text","text": "The source model image:"}
        
        messages[0]['content'].append(text_1)
        image_template={ "type": "image",
                        "image": cloth_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)
        
        messages[0]['content'].append(text_2)
        image_template={ "type": "image",
                        "image": model_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)

        text_3 = {"type": "text","text": instruct_template}
        messages[0]['content'].append(text_3)
        
    elif task_type == 'multi-view tryon':
        # QwenVL input template
        messages = [{"role": "user","content":[]}]
        text_1 = {"type": "text","text": "The front view of the cloth:"}
        text_2 = {"type": "text","text": "The back view of the cloth:"}
        text_3 = {"type": "text","text": "The reference model image:"}
        text_4 = {"type": "text","text": instruct_template}
        
        messages[0]['content'].append(text_1)
        image_template={ "type": "image",
                        "image": cloth_path_list[0],
                        "resized_height": height,
                        "resized_width": width,}
        messages[0]['content'].append(image_template)

        messages[0]['content'].append(text_2)
        image_template={ "type": "image",
                        "image": cloth_path_list[1],
                        "resized_height": height,
                        "resized_width": width,}
        messages[0]['content'].append(image_template)

        messages[0]['content'].append(text_3)
        image_template={ "type": "image",
                        "image": model_path,
                        "resized_height": height,
                        "resized_width": width}
        messages[0]['content'].append(image_template)

        messages[0]['content'].append(text_4)
        
    elif task_type == 'multi-cloth tryon':
        messages = [{"role": "user","content":[]}]
        text_1 = {"type": "text","text": "The upper body clothing:"}
        text_2 = {"type": "text","text": "The lower body clothing:"}
        text_3 = {"type": "text","text": "The reference model image: "}
        text_4 = {"type": "text","text": instruct_template}
    
        messages[0]['content'].append(text_1)
        image_template={ "type": "image",
                        "image": cloth_path_list[0],
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)

        messages[0]['content'].append(text_2)
        image_template={ "type": "image",
                        "image": cloth_path_list[1],
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)
        
        messages[0]['content'].append(text_3)
        image_template={ "type": "image",
                        "image": model_path,
                        "resized_height": qwenvl_height,
                        "resized_width": qwenvl_width,}
        messages[0]['content'].append(image_template)

        messages[0]['content'].append(text_4)
            
    return messages


def image_process(qwenvl_processor, prompt, model_path, cloth_path, cloth_path_list, pose_path,
                  task_type='tryon', height=1024, width=768, qwenvl_image_height=756, qwenvl_image_width=504):
    """
    Process input images and prepare them for inference
    """
    vae_processor = VaeImageProcessor(vae_scale_factor=8)

    if len(model_path) > 0:
        id_name = model_path.split('/')[-1].split('.')[0]
    else:
        id_name = cloth_path.split('/')[-1].split('.')[0] if cloth_path else cloth_path_list[0].split('/')[-1].split('.')[0]
    save_subdir = os.path.join(task_type, id_name)

    if len(model_path) > 0:
        model_image = Image.open(model_path).convert('RGB')
    else:
        model_image = None

    if cloth_path and len(cloth_path) > 0:
        cloth_image = Image.open(cloth_path).convert('RGB')
    else:
        cloth_image = None

    if cloth_path_list and len(cloth_path_list) > 0:
        cloth_image_list = []
        for i in cloth_path_list:
            cloth_image_list.append(Image.open(i).convert('RGB'))
    else:
        cloth_image_list = None

    if len(pose_path) > 0:
        pose_image = Image.open(pose_path).convert('RGB')
    else:
        pose_image = None
    

    # 设置learnable query的shape,这里learn_query的shape为一张756*504图片输入qwen2-vl后对应的token数量
    # 756/14 = 54, 504/14 = 36, 
    if task_type == 'tryon':
        qwenvl_message = gen_message_for_qwenvl(prompt, model_path, cloth_path, height=qwenvl_image_height, width=qwenvl_image_width, task_type='tryon')
        qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[cloth_image, model_image], padding='max_length',
                                        return_tensors="pt", max_length=2500,
                                        learn_query_grid_thw=torch.tensor([1,54,36]))
    elif task_type == 'cloth restruct':
        qwenvl_message = gen_message_for_qwenvl(prompt, model_path, cloth_path, height=qwenvl_image_height, width=qwenvl_image_width, task_type='cloth restruct')
        qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[model_image], padding='max_length',
                                        return_tensors="pt", max_length=1600,
                                        learn_query_grid_thw=torch.tensor([1,54,36]))       
    elif task_type == 'model-free tryon':
        qwenvl_message = gen_message_for_qwenvl(prompt, model_path, cloth_path, height=768, width=504, task_type='model-free tryon')
        qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[cloth_image], padding='max_length',
                                        return_tensors="pt", max_length=1600,
                                        learn_query_grid_thw=torch.tensor([1,54,36]))
    elif task_type == 'model-to-model tryon':
        qwenvl_message = gen_message_for_qwenvl(prompt, model_path, cloth_path, height=768, width=504, task_type='model-to-model tryon')
        qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[cloth_image, model_image], padding='max_length',
                                        return_tensors="pt", max_length=2500,
                                        learn_query_grid_thw=torch.tensor([1,54,36]))
    elif task_type == 'multi-view tryon':
        qwenvl_message = gen_message_for_qwenvl(prompt, model_path, cloth_path, cloth_path_list, height=768, width=512, task_type='multi-view tryon')
        qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[*cloth_image_list, model_image], padding='max_length',
                                        return_tensors="pt", max_length=2500,
                                        learn_query_grid_thw=torch.tensor([1,54,36]))   
    elif task_type == 'multi-cloth tryon':
        qwenvl_message = gen_message_for_qwenvl(prompt, model_path, cloth_path, cloth_path_list, height=768, width=512, task_type='multi-cloth tryon')
        qwenvl_inputs = qwenvl_processor(qwenvl_message, aug_image_list=[*cloth_image_list, model_image], padding='max_length',
                                        return_tensors="pt", max_length=2500,
                                        learn_query_grid_thw=torch.tensor([1,54,36]))   
    else:
        raise ValueError(f"Invalid task type: {task_type}")
    
    model_input = vae_processor.preprocess(model_image, height=height, width=width) if model_image is not None else None
    
    if cloth_image is not None:
        cloth_input = vae_processor.preprocess(cloth_image, height=height, width=width)
    else:
        cloth_input = None
        
    if cloth_image_list is not None:
        cloth_input_list = []
        for i in cloth_image_list:
            cloth_input_list.append(vae_processor.preprocess(i, height=height, width=width))
    else:
        cloth_input_list = None

    pose_input = vae_processor.preprocess(pose_image, height=height, width=width) if pose_image is not None else None

    qwenvl_inputs = {
        'input_ids': qwenvl_inputs['text_inputs']['input_ids'].cuda(),
        'attention_mask': qwenvl_inputs['text_inputs']['attention_mask'].cuda(),
        'pixel_values': qwenvl_inputs['image_inputs']['pixel_values'].squeeze(dim=0).cuda().to(torch.bfloat16),
        'image_grid_thw': qwenvl_inputs['image_inputs']['image_grid_thw'].squeeze(dim=0).cuda()
    }

    model_input = model_input.cuda().to(torch.bfloat16) if model_input is not None else None
    cloth_input = cloth_input.cuda().to(torch.bfloat16) if cloth_input is not None else None
    if cloth_input_list is not None:
        for i in range(len(cloth_input_list)):
            cloth_input_list[i] = cloth_input_list[i].cuda().to(torch.bfloat16)
    pose_input = pose_input.cuda().to(torch.bfloat16) if pose_input is not None else None

    return model_input, cloth_input, cloth_input_list, pose_input, qwenvl_inputs, save_subdir


def run_inference(args):
    """
    Main function to execute inference
    """
    # Set default parameters based on task type
    if args.task_type == 'tryon':
        if not args.model_path or not args.cloth_path:
            raise ValueError("tryon task requires both model_path and cloth_path")
        height, width = 1024, 768
    elif args.task_type == 'cloth restruct':
        if not args.model_path:
            raise ValueError("cloth restruct task requires model_path")
        height, width = 1024, 768
    elif args.task_type == 'model-free tryon':
        if not args.cloth_path:
            raise ValueError("model-free tryon task requires cloth_path")
        height, width = 768, 576
    elif args.task_type == 'model-to-model tryon':
        if not args.model_path or not args.cloth_path:
            raise ValueError("model-to-model tryon task requires both model_path and cloth_path")
        height, width = 1024, 768
    elif args.task_type == 'multi-view tryon':
        if not args.model_path or not args.cloth_paths or len(args.cloth_paths) < 2:
            raise ValueError("multi-view tryon task requires model_path and at least 2 cloth_paths (front and back)")
        height, width = 768, 576
    elif args.task_type == 'multi-cloth tryon':
        if not args.model_path or not args.cloth_paths or len(args.cloth_paths) < 2:
            raise ValueError("multi-cloth tryon task requires model_path and at least 2 cloth_paths (upper and lower)")
        height, width = 1024, 768
    else:
        raise ValueError(f"Unsupported task type: {args.task_type}")

    qwenvl_processor = TryonQwen2VLProcessor.from_pretrained(args.qwenvl_processor_path)
    
    # Process image inputs
    model_input, cloth_input, cloth_input_list, pose_input, qwenvl_inputs, save_subdir = image_process(
        qwenvl_processor, args.prompt, args.model_path, args.cloth_path, args.cloth_paths, args.pose_path, 
        args.task_type, height=height, width=width
    )

    # Print input information
    print(f"Input shape information:")
    print(f"input_ids: {qwenvl_inputs['input_ids'].shape}")
    print(f"attention_mask: {qwenvl_inputs['attention_mask'].shape}")
    print(f"pixel_values: {qwenvl_inputs['pixel_values'].shape}")
    print(f"image_grid_thw: {qwenvl_inputs['image_grid_thw'].shape}")

    # Initialize pipeline
    pipeline = init_pipeline(
        flux_path=args.flux_path,
        ckpt_path=args.ckpt_path
    )

    # Create output directory
    os.makedirs(os.path.join(args.output_dir, save_subdir), exist_ok=True)
    
    # Initialize image and mask
    init_image = torch.zeros((1, 3, height, width), dtype=torch.bfloat16, device=torch.device('cuda'))
    init_mask = torch.ones((1, 3, height, width), dtype=torch.bfloat16, device=torch.device('cuda'))

    # Prepare condition images
    if args.task_type == 'tryon':
        condition_images = [cloth_input, model_input]
    elif args.task_type == 'cloth restruct':
        condition_images = [model_input]
    elif args.task_type == 'model-free tryon':
        condition_images = [cloth_input]
    elif args.task_type == 'model-to-model tryon':
        condition_images = [cloth_input, model_input]
    elif args.task_type in ['multi-view tryon', 'multi-cloth tryon']:
        condition_images = [*cloth_input_list, model_input]

    # Execute inference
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
            task_type=args.task_type,
        )
    
    # Save results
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
    parser.add_argument('--cloth_path', type=str, default='',
                       help='Clothing image path (for single clothing tasks)')
    parser.add_argument('--cloth_paths', type=str, nargs='+', default=None,
                       help='List of clothing image paths (for multi-view/multi-cloth tasks)')
    parser.add_argument('--pose_path', type=str, default='',
                       help='Pose image path')
    
    # Model path arguments
    parser.add_argument('--flux_path', type=str, 
                       default='/root/data/zhangwei/dataset/precess/ckpt/flux-fill',
                       help='Flux model path')
    parser.add_argument('--ckpt_path', type=str,
                       default='/root/data/FreeTryonv2Final/paper/flux/FluxFill_v2_1024/full/checkpoint-10000',
                       help='Checkpoint path')
    parser.add_argument('--qwenvl_processor_path', type=str,
                       default='/root/data/zhangwei/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn',
                       help='Qwen2VL processor path')
    
    # Inference parameters
    parser.add_argument('--guidance_scale', type=float, default=30.0,
                       help='Guidance scale')
    parser.add_argument('--num_inference_steps', type=int, default=30,
                       help='Number of inference steps')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    
    # Validate arguments based on task type
    if args.task_type in ['tryon', 'model-to-model tryon'] and (not args.model_path or not args.cloth_path):
        raise ValueError(f"{args.task_type} task requires both model_path and cloth_path")
    elif args.task_type == 'cloth restruct' and not args.model_path:
        raise ValueError("cloth restruct task requires model_path")
    elif args.task_type == 'model-free tryon' and not args.cloth_path:
        raise ValueError("model-free tryon task requires cloth_path")
    elif args.task_type == 'multi-view tryon' and (not args.model_path or not args.cloth_paths or len(args.cloth_paths) < 2):
        raise ValueError("multi-view tryon task requires model_path and at least 2 cloth_paths (front and back)")
    elif args.task_type == 'multi-cloth tryon' and (not args.model_path or not args.cloth_paths or len(args.cloth_paths) < 2):
        raise ValueError("multi-cloth tryon task requires model_path and at least 2 cloth_paths (upper and lower)")
    
    run_inference(args) 