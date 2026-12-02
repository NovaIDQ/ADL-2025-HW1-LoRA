"""
Utility functions for ADL Homework 2/3:
- get_prompt(instruction: str) -> str
- get_bnb_config() -> BitsAndBytesConfig

This module is imported directly by the TA for evaluation.
"""


def get_prompt(instruction: str) -> str:
    """
    Build the full prompt string fed into the Qwen3-4B model.

    Qwen3 uses the ChatML format:
      <|im_start|>system
      {system_message}<|im_end|>
      <|im_start|>user
      {instruction}<|im_end|>
      <|im_start|>assistant

    Args:
        instruction: The user instruction text (e.g. "翻译成文言文\n春天来了，花儿都开了。")

    Returns:
        The complete prompt string ready for the model.
    """
    system_msg = (
        "You are a helpful assistant that translates between "
        "Classical Chinese (文言文) and Vernacular Chinese (白话文). "
        "Always output only the translation result without any extra explanation."
    )

    prompt = (
        "<|im_start|>system\n"
        f"{system_msg}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{instruction}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt


def _is_bf16_supported() -> bool:
    """Check whether bf16 is supported on the current CUDA device."""
    import torch
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    return cap[0] >= 8


def get_bnb_config():
    """
    Return the bitsandbytes 4-bit quantization configuration
    used for loading the Qwen3-4B base model efficiently.

    Returns:
        BitsAndBytesConfig configured for 4-bit QLoRA
        (NF4, double quantization, bf16/fp16 compute dtype).
    """
    import torch
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if _is_bf16_supported() else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )
    return bnb_config
