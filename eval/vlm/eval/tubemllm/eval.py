import os
import json
import argparse
from PIL import Image

import yaml
import torch
import pandas as pd
from peft import LoraConfig, get_peft_model
from accelerate import infer_auto_device_map, dispatch_model

from data.data_utils import add_special_tokens, pil_img2rgb
from data.transforms import ImageTransform
from modeling.bagel import (
    BagelConfig, 
    Bagel, 
    Qwen2Config, 
    Qwen2ForCausalLM, 
    SiglipVisionConfig, 
    SiglipVisionModel,
)
from modeling.qwen2 import Qwen2Tokenizer
from safetensors.torch import load_file
from train.lora_modules import LORA_TARGET_MODULES_VISGEN, EXTRA_MODULES


def load_model_and_tokenizer_dispatched(args):
    llm_config = Qwen2Config.from_json_file(os.path.join(args.model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module ="Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(args.model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    config = BagelConfig(
        visual_gen=False,
        visual_und=True,
        llm_config=llm_config, 
        vit_config=vit_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
    )
    language_model = Qwen2ForCausalLM(llm_config)
    vit_model = SiglipVisionModel(vit_config)
    model = Bagel(language_model, vit_model, config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    model_state_dict_path = os.path.join(args.model_path, "ema.safetensors")
    model_state_dict = load_file(model_state_dict_path, device="cpu")
    msg = model.load_state_dict(model_state_dict, strict=False)
    print(msg)
    del model_state_dict

    # Perform device mapping
    model = model.to(torch.bfloat16)
    max_memory = {i: f"{12}GiB" for i in range(torch.cuda.device_count())}
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        dtype=torch.bfloat16,
        no_split_module_classes=["Qwen2MoTDecoderLayer", ]
    )

    # Ensure the below modules are on the same device
    same_device_modules = [
        'language_model.model.embed_tokens',
        'time_embedder',
        'latent_pos_embed',
        'vae2llm',
        'llm2vae',
        'connector',
        'vit_pos_embed'
    ]
    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
            else:
                device_map[k] = "cuda:0"
    else:
        first_device = device_map.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
    
    # Dispatch the model based on device mapping
    model = dispatch_model(
        model,
        device_map=device_map,
        offload_buffers=True,
        force_hooks=True,
        offload_dir="/tmp/offload"
    )
    model = model.eval()

    return model, tokenizer, new_token_ids


def load_model_with_adapter_and_tokenizer_dispatched(args):
    llm_config = Qwen2Config.from_json_file(os.path.join(args.model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module ="Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(args.model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    config = BagelConfig(
        visual_gen=False,
        visual_und=True,
        llm_config=llm_config, 
        vit_config=vit_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
    )
    language_model = Qwen2ForCausalLM(llm_config)
    vit_model = SiglipVisionModel(vit_config)
    model = Bagel(language_model, vit_model, config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Load pre-trained weight
    model_state_dict_path = os.path.join(args.model_path, "ema.safetensors")
    model_state_dict = load_file(model_state_dict_path, device="cpu")
    msg = model.load_state_dict(model_state_dict, strict=False)
    print(msg)
    del model_state_dict

    # Load adapter weight
    print("Injecting LoRA ...")
    lora_config = LoraConfig(
        r=args.lora_r,
        target_modules=LORA_TARGET_MODULES_VISGEN,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        modules_to_save=EXTRA_MODULES,
    )
    model = get_peft_model(model, peft_config=lora_config)
    adapter_state_dict_path = os.path.join(args.adapter_path, "model.safetensors")
    adapter_state_dict = load_file(adapter_state_dict_path)
    msg = model.load_state_dict(adapter_state_dict, strict=False)
    del adapter_state_dict

    # Perform device mapping
    model = model.to(torch.bfloat16)
    max_memory = {i: f"{12}GiB" for i in range(torch.cuda.device_count())}
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        dtype=torch.bfloat16,
        no_split_module_classes=["Qwen2MoTDecoderLayer", ]
    )

    # Ensure the below modules are on the same device
    same_device_modules = [
        'base_model.model.language_model.model.embed_tokens',
        'base_model.model.time_embedder',
        'base_model.model.latent_pos_embed',
        'base_model.model.vae2llm',
        'base_model.model.llm2vae',
        'base_model.model.connector',
        'base_model.model.vit_pos_embed'
    ]
    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
            else:
                device_map[k] = "cuda:0"
    else:
        first_device = device_map.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
    
    # Dispatch the model based on device mapping
    model = dispatch_model(
        model,
        device_map=device_map,
        offload_buffers=True,
        force_hooks=True,
        offload_dir="/tmp/offload"
    )
    model = model.eval()

    return model, tokenizer, new_token_ids


def build_transform_with_config(config_path: str):
    with open(config_path, "r") as f:
        data_config = yaml.safe_load(f)

    max_image_size = data_config['vlm_sft']['image_transform_args']['max_image_size']
    min_image_size = data_config['vlm_sft']['image_transform_args']['min_image_size']
    image_stride = data_config['vlm_sft']['image_transform_args']['image_stride']
    max_pixels = data_config['vlm_sft']['image_transform_args']['max_pixels']

    image_transform = ImageTransform(
        max_image_size=max_image_size,
        min_image_size=min_image_size,
        image_stride=image_stride,
        max_pixels=max_pixels,
    )

    return image_transform


def process_conversation(images, conversation):
    images = [pil_img2rgb(image) for image in images]
    return images, conversation


if __name__ == "__main__":

    # The dataset config file for image transform. Must contain 'vlm_sft'
    dataset_config = ""
    image_root = ""

    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, help="Directory to save text output.")
    parser.add_argument("--jsonl_file", type=str, help="Test dataset encoded as JSONL file.")
    parser.add_argument("--model-path", type=str, default="hf/BAGEL-7B-MoT/", required=True)
    parser.add_argument("--inject-lora", action="store_true")
    parser.add_argument("--adapter_path", type=str, required=False)
    parser.add_argument("--lora_r", type=int, help="The rank for LoRA adapter.", required=False)
    parser.add_argument("--lora_alpha", type=int, help="The alpha for LoRA adapter.", required=False)

    args = parser.parse_args()

    if args.inject_lora:
        model, tokenizer, new_token_ids = load_model_with_adapter_and_tokenizer_dispatched(args)
    else:
        model, tokenizer, new_token_ids = load_model_and_tokenizer_dispatched(args)
    # Prepare transform
    image_transform = build_transform_with_config(dataset_config)

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f'[test] total_params: {total_params}B')

    os.makedirs(args.out_dir, exist_ok=True)

    # Load JSONL dataset indexing file
    with open(args.jsonl_file, "r") as f:
        lines = f.readlines()
    # Use CSV Table to store the results
    records = []
    for line in lines:
        data_item = json.loads(line)
        image = os.path.join(image_root, data_item["image"])
        question = data_item["conversations"][0]["value"].strip("<image>\n")  # Hard coding
        answer = data_item["conversations"][1]["value"]  # Hard coding
        images, conversation = process_conversation(images, question)
        images = [Image.open(image).convert("RGB")]

        response = model.chat(
            tokenizer, 
            new_token_ids,
            image_transform,
            images=images,
            prompt=conversation,
            max_length=20,
        )
        # print(data_item["image"], question, answer, response, sep='\t', file=fout)
        records.append({
            "image": data_item["image"],
            "question": question,
            "gt": answer,
            "response": response,
        })
    records.sort(key=lambda rec: rec["image"])
    df = pd.DataFrame(data=records)
    df.to_csv(os.path.join(args.out_dir, os.path.basename(args.jsonl_file).removesuffix(".jsonl") + ".csv"),
              sep=",", index=False)
