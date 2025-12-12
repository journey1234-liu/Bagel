# Adapted from inference.ipynb
import os
import json
import random
import argparse

from PIL import Image
import torch
import numpy as np
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights, dispatch_model
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file

from data.transforms import ImageTransform
from data.data_utils import add_special_tokens
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.autoencoder import load_ae
from inferencer import InterleaveInferencer
from train.lora_modules import LORA_TARGET_MODULES_VISGEN, EXTRA_MODULES


# TODO: Change seed to observe the dependency
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def sizeof_dtype_bytes(dtype):
    if dtype == torch.float16:
        return 2
    if dtype == torch.float32:
        return 4
    if dtype == torch.bfloat16:
        return 2
    # fallback
    return 2


if __name__ == "__main__":

    # Test dataset path
    freezed_path = ""
    image_path = ""

    parser = argparse.ArgumentParser(description="Generate images using CausalFusion model.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the generated images.")
    parser.add_argument("--metadata_file", type=str, required=True,
                        help="JSON file containing lines of metadata for each prompt")
    parser.add_argument("--cfg_text_scale", type=float, default=4.0)
    parser.add_argument("--cfg_img_scale", type=float, default=2.0)
    parser.add_argument("--max_latent_size", type=int, default=64)
    parser.add_argument("--think", action="store_true")
    parser.add_argument('--model-path', type=str, default='hf/BAGEL-7B-MoT/')
    parser.add_argument('--inject-lora', action="store_true")
    parser.add_argument('--lora_r', type=int, help="The rank for LoRA adapter.", required=False)
    parser.add_argument('--lora_alpha', type=int, help="The alpha for LoRA adapter.", required=False)
    args = parser.parse_args()

    # Model initialization
    model_path = args.model_path

    # LLM config preparing
    llm_config = Qwen2Config.from_json_file(os.path.join(freezed_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    # ViT config preparing
    vit_config = SiglipVisionConfig.from_json_file(os.path.join(freezed_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    # VAE loading
    vae_model, vae_config = load_ae(local_path=os.path.join(freezed_path, "ae.safetensors"))

    # Bagel config preparing
    config = BagelConfig(
        visual_gen=True,
        visual_und=False,
        llm_config=llm_config, 
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
        latent_patch_size=2,
        max_latent_size=64,
    )

    # NOTE: Step 1, prepare network backbone
    language_model = Qwen2ForCausalLM(llm_config)
    vit_model      = SiglipVisionModel(vit_config)
    model          = Bagel(language_model, vit_model, config)
    # model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
    # model          = Bagel(language_model, None, config)  # NOTE: Following training config

    # NOTE: Step 2, load original weights if using LoRA, else load full-finetuned weights
    if args.inject_lora:
        model_state_dict_path = os.path.join(freezed_path, "ema.safetensors")
        model_state_dict = load_file(model_state_dict_path, device="cpu")
        msg = model.load_state_dict(model_state_dict, strict=False)
        del model_state_dict
    else:
        print("Loading Full fine-tuned weights")
        model_state_dict_path = os.path.join(model_path, "ema.safetensors")
        model_state_dict = load_file(model_state_dict_path, device="cpu")
        msg = model.load_state_dict(model_state_dict, strict=False)
        del model_state_dict

    # NOTE: Step 2, load LoRA adapter weights if specified
    if args.inject_lora:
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
        adapter_state_dict_path = os.path.join(model_path, "model.safetensors")
        adapter_state_dict = load_file(adapter_state_dict_path)
        msg = model.load_state_dict(adapter_state_dict, strict=False)
        del adapter_state_dict

    # Compute device mapping for current model
    model = model.to(torch.bfloat16)  # explicitly convert to torch.bfloat16
    max_memory = {i: f"{12}GiB" for i in range(torch.cuda.device_count())}
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        dtype=torch.bfloat16,
        no_split_module_classes=["Qwen2MoTDecoderLayer", ]
    )

    # Ensure the below modules are on the same device
    if args.inject_lora:
        same_device_modules = [
            'base_model.model.language_model.model.embed_tokens',
            'base_model.model.time_embedder',
            'base_model.model.latent_pos_embed',
            'base_model.model.vae2llm',
            'base_model.model.llm2vae',
            'base_model.model.connector',
            'base_model.model.vit_pos_embed'
        ]
    else:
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

    # Load model checkpoint and dispatch it across devices
    # Thanks @onion-liu: https://github.com/ByteDance-Seed/Bagel/pull/8
    # model = load_checkpoint_and_dispatch(
    #     model,
    #     checkpoint=os.path.join(model_path, "model.safetensors"),
    #     device_map=device_map,
    #     offload_buffers=True,
    #     dtype=torch.bfloat16,
    #     force_hooks=True,
    #     offload_folder="/tmp/offload"
    # )
    model = dispatch_model(
        model,
        device_map=device_map,
        offload_buffers=True,
        force_hooks=True,
        offload_dir="/tmp/offload"
    )
    model = model.eval()
    print('Model loaded')

    # Load metadata
    with open(args.metadata_file, "r") as f:
        tmpdatas = json.load(f)
    metadatas = []
    for k, v in tmpdatas.items():
        tmp = v
        tmp['path'] = tmp['id']
        tmp['id'] = k
        metadatas.append(tmp)
    # Now load only part of the metadata for inference
    total_metadatas = len(metadatas)
    start = 0
    end = 202
    touse_metadatas = metadatas[start:]

    # Tokenizer Preparing
    tokenizer = Qwen2Tokenizer.from_pretrained(freezed_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Image Transform of resizing.
    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)

    # Inferencer Preparing
    inferencer = InterleaveInferencer(
        model=model, 
        vae_model=vae_model, 
        tokenizer=tokenizer, 
        vae_transform=vae_transform, 
        vit_transform=vit_transform, 
        new_token_ids=new_token_ids
    )

    inference_hyper=dict(
        cfg_text_scale=4.0,
        cfg_img_scale=2.0,
        cfg_interval=[0.0, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="text_channel",
        # enable_taylorseer=True,  # BUG: Enabling TaylorSeer causes dimension mismatch
    )

    # Create folder for saving
    os.makedirs(args.output_dir, exist_ok=True)

    for ind, metadata in enumerate(touse_metadatas):
        print("Metadata ", ind, ":", end=" ")
        try:
            image = Image.open(os.path.join(image_path, metadata['path']))
            prompt = metadata['prompt']
            print(prompt)
            sub_dir = os.path.splitext("_".join(metadata["path"].split(os.path.sep)))[0]
            print("Save sub-directory: ", sub_dir)
            os.makedirs(f"{args.output_dir}/{sub_dir}", exist_ok=True)

            output_dict = inferencer(image=image, text=prompt, save_interm=True, **inference_hyper)
            output_imgs_keys = [k for k in output_dict.keys() if "image-step" in k]
            for k in output_imgs_keys:
                step_num = k.split("-")[-1]
                save_name = "_".join(metadata["path"].split(os.path.sep)).removesuffix(".png")
                save_name = f"{save_name}_step_{step_num}.png"
                print("Save image: ", f"{args.output_dir}/{sub_dir}/{save_name}")
                output_dict[k].save(f"{args.output_dir}/{sub_dir}/{save_name}")

        except FileNotFoundError as f_err:
            print("File Not Found for ", metadata['path'])
            continue
