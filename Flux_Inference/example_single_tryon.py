#!/usr/bin/env python3
"""
Single Tryon Inference Tool Usage Examples
专门用于单件试穿任务的推理工具使用示例
"""

import subprocess
import sys
import os

def run_basic_tryon_example():
    """基础试穿示例"""
    print("=== 基础试穿示例 ===")
    cmd = [
        sys.executable, "single_tryon_inference.py",
        "--prompt", "Please use the light grey marl long-sleeved t-shirt to replace the light grey short-sleeved t-shirt the model is currently wearing.",
        "--model_path", "anonymous/dataset/HR-VITON/test/image/09085_00.jpg",
        "--cloth_path", "anonymous/dataset/HR-VITON/test/cloth/11916_00.jpg",
        "--pose_path", "anonymous/dataset/HR-VITON/test/dwpose/09085_00.jpg",
        "--output_dir", "output",
        "--flux_path", "anonymous/dataset/precess/ckpt/flux_fill",
        "--ckpt_path", "/Anonymous",
        "--qwenvl_processor_path", "anonymous/qwenvl_dit/qwenvl_dit_ckpt/qwen2b-modified-learn"
    ]
    print("命令:", " ".join(cmd))
    # subprocess.run(cmd)

def run_custom_tryon_example():
    """自定义试穿示例"""
    print("\n=== 自定义试穿示例 ===")
    cmd = [
        sys.executable, "single_tryon_inference.py",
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
    print("命令:", " ".join(cmd))
    print("注意: 请根据实际文件位置更新路径")

def run_tryon_without_pose():
    """无姿态信息的试穿示例"""
    print("\n=== 无姿态信息的试穿示例 ===")
    cmd = [
        sys.executable, "single_tryon_inference.py",
        "--prompt", "Please try on this blue shirt on the model.",
        "--model_path", "/path/to/your/model.jpg",
        "--cloth_path", "/path/to/your/cloth.jpg",
        "--output_dir", "/path/to/output",
        "--flux_path", "/path/to/flux/model",
        "--ckpt_path", "/path/to/checkpoint",
        "--qwenvl_processor_path", "/path/to/qwenvl/processor"
    ]
    print("命令:", " ".join(cmd))
    print("注意: 此示例不包含pose_path参数")

def run_high_quality_tryon():
    """高质量试穿示例（更多推理步数）"""
    print("\n=== 高质量试穿示例 ===")
    cmd = [
        sys.executable, "single_tryon_inference.py",
        "--prompt", "Please use the elegant black dress to replace the current outfit on the model.",
        "--model_path", "/path/to/your/model.jpg",
        "--cloth_path", "/path/to/your/cloth.jpg",
        "--pose_path", "/path/to/your/pose.jpg",
        "--output_dir", "/path/to/output",
        "--flux_path", "/path/to/flux/model",
        "--ckpt_path", "/path/to/checkpoint",
        "--qwenvl_processor_path", "/path/to/qwenvl/processor",
        "--guidance_scale", "35.0",
        "--num_inference_steps", "50"
    ]
    print("命令:", " ".join(cmd))
    print("注意: 使用更高的guidance_scale和更多推理步数以获得更高质量的结果")

def show_help():
    """显示帮助信息"""
    print("\n=== 帮助信息 ===")
    cmd = [sys.executable, "single_tryon_inference.py", "--help"]
    subprocess.run(cmd)

def show_parameter_guide():
    """显示参数指南"""
    print("\n=== 参数指南 ===")
    print("必需参数:")
    print("  --prompt: 描述试穿任务的文本提示")
    print("  --model_path: 模特图像路径")
    print("  --cloth_path: 服装图像路径")
    print("  --output_dir: 输出目录")
    print()
    print("可选参数:")
    print("  --pose_path: 姿态图像路径（可选）")
    print("  --flux_path: Flux模型路径")
    print("  --ckpt_path: 检查点路径")
    print("  --qwenvl_processor_path: Qwen2VL处理器路径")
    print("  --guidance_scale: 引导尺度（默认: 30.0）")
    print("  --num_inference_steps: 推理步数（默认: 30）")

def show_usage_tips():
    """显示使用技巧"""
    print("\n=== 使用技巧 ===")
    print("1. 图像质量:")
    print("   - 确保模特图像清晰，人物完整可见")
    print("   - 服装图像应该是正面视图，背景简单")
    print("   - 姿态图像有助于提高试穿效果")
    print()
    print("2. 提示词技巧:")
    print("   - 详细描述要替换的服装")
    print("   - 指定服装的颜色、款式、材质等")
    print("   - 可以描述期望的试穿效果")
    print()
    print("3. 参数调优:")
    print("   - 增加num_inference_steps可获得更高质量结果")
    print("   - 调整guidance_scale可控制生成结果的创造性")
    print("   - 建议guidance_scale范围: 20-40")
    print()
    print("4. 输出管理:")
    print("   - 结果保存在output_dir/tryon/image_name/output.png")
    print("   - 每次运行会创建新的输出目录")
    print("   - 确保有足够的磁盘空间")

def show_troubleshooting():
    """显示故障排除"""
    print("\n=== 故障排除 ===")
    print("常见问题及解决方案:")
    print()
    print("1. CUDA内存不足:")
    print("   - 减少num_inference_steps")
    print("   - 关闭其他GPU程序")
    print("   - 使用更小的图像尺寸")
    print()
    print("2. 文件路径错误:")
    print("   - 检查所有文件路径是否正确")
    print("   - 确保文件存在且有读取权限")
    print("   - 使用绝对路径避免路径问题")
    print()
    print("3. 模型加载失败:")
    print("   - 检查flux_path和ckpt_path是否正确")
    print("   - 确保模型文件完整")
    print("   - 检查磁盘空间是否充足")
    print()
    print("4. 输出质量不佳:")
    print("   - 增加num_inference_steps")
    print("   - 调整guidance_scale")
    print("   - 检查输入图像质量")
    print("   - 确保提示词描述准确")

if __name__ == "__main__":
    print("单件试穿推理工具使用示例")
    print("=" * 80)
    
    # 显示帮助信息
    show_help()
    
    # 显示参数指南
    show_parameter_guide()
    
    # 显示使用技巧
    show_usage_tips()
    
    # 显示故障排除
    show_troubleshooting()
    
    # 显示各种示例
    run_basic_tryon_example()
    run_custom_tryon_example()
    run_tryon_without_pose()
    run_high_quality_tryon()
    
    print("\n" + "=" * 80)
    print("注意事项:")
    print("1. 命令已注释，防止意外执行")
    print("2. 请根据实际文件位置更新路径")
    print("3. 确保所有依赖已正确安装")
    print("4. 确保有足够的GPU内存")
    print("5. 工具会自动验证必需参数")
    print("6. 此工具专门用于单件试穿任务")
    print("7. 支持有姿态和无姿态两种模式")
    print("8. 输出图像尺寸为1024x768") 