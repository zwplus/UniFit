import torch
from transformers import (
    BaseImageProcessor,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    PreTrainedModel,
    T5EncoderModel,
    T5TokenizerFast,
)

class Qwen2Connector(torch.nn.Module):
    def __init__(self, input_dim=1536, output_dim=4096):
        super().__init__()
        self.up_linear = torch.nn.Linear(input_dim, output_dim*3)
        self.down_linear = torch.nn.Linear(output_dim*3, output_dim)
        self.dtype = self.up_linear.weight.device

    def forward(self, x):
        return self.down_linear(torch.nn.functional.silu(self.up_linear(x)))

def build_REPA(hidden_size=1536, projector_dim=3072, z_dim=1536):
    return torch.nn.Sequential(
                torch.nn.Linear(hidden_size, projector_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(projector_dim, projector_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(projector_dim, z_dim),
            )


def initialize_weights(model):
    def _basic_init(module):
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
    model.apply(_basic_init)


def tokenize_prompt(tokenizer, prompt, max_sequence_length, add_special_tokens=False):
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_length=False,
        return_overflowing_tokens=False,
        add_special_tokens=add_special_tokens,
        return_tensors="pt",
    )    
    text_input_ids = text_inputs.input_ids
    return text_input_ids


