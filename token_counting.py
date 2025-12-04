# A script that performs token counting for TubeMLLM dataset.
import os
from PIL import Image
from typing import Any, Dict
from argparse import ArgumentParser

from transformers.tokenization_utils import PreTrainedTokenizer

from data.transforms import ImageTransform
from data.data_utils import add_special_tokens, patchify

from modeling.qwen2 import Qwen2Tokenizer


def compute_num_tokens_per_sample(
    src_folder: str,
    sample_name: str,
    sample_dict: Dict[str, str],
    add_prompt: bool,
    add_vae: bool,
    add_vit: bool,
    tokenizer: PreTrainedTokenizer,
    vae_transform: Any | None,
    vae_image_downsample: int | None,
    vit_transform: Any | None,
    vit_patch_size: int | None,
):
    """
    Computing number of tokens for one sample. Can be used with multiprocessing
    for parallel computation.

    :param src_folder: The dataset folder
    :type src_folder: str
    :param sample_name: The sample name as dictionary key
    :type sample_name: str
    :param sample_dict: The sample content, including relative path and prompt
    :type sample_dict: Dict[str, str]
    :param add_prompt: Whether to count text tokens
    :type add_prompt: bool
    :param add_vae: Whether to count VAE image tokens
    :type add_vae: bool
    :param add_vit: Whether to count ViT image tokens
    :type add_vit: bool
    :param tokenizer: The tokenizer for text
    :type tokenizer: PreTrainedTokenizer
    :param vae_transform: VAE transform for image resize. Pass None to disable
    :type vae_transform: Any | None
    :param vae_image_downsample: VAE latent downsampling. Pass None to disable
    :type vae_image_downsample: int | None
    :param vit_transform: ViT transform for image resize. Pass None to disable
    :type vit_transform: Any | None
    :param vit_patch_size: ViT patch size for tokenization. Pass None to disable
    :type vit_patch_size: int | None
    """

    # First we derive from the sample dictionary necessary components
    rela_path = sample_dict["id"]
    prompt = sample_dict["prompt"]
    full_path = os.path.join(src_folder, rela_path)

    print("Number of tokens for ", sample_name, " :", end=" ")

    num_tokens, text_tokens, vae_tokens, vit_tokens = 0, 0, 0, 0
    if add_prompt:
        text_tokens = len(tokenizer.encode(prompt))
        num_tokens += text_tokens
    if not add_vae and not add_vit:
        sample_dict.update({
            "tokens": num_tokens,
            "text_tokens": text_tokens,
            "vae_tokens": vae_tokens,
            "vit_tokens": vit_tokens,
        })
        print(num_tokens)
        return (sample_name, sample_dict)  # Exit to avoid loading image

    pil_img = Image.open(full_path).convert(mode="RGB")

    if add_vae and vae_transform is not None and vae_image_downsample is not None:
        vae_image_tensor = vae_transform(pil_img)
        H, W = vae_image_tensor.shape[1:]
        h = H // vae_image_downsample
        w = W // vae_image_downsample
        vae_tokens = 2 * w * h  # Include tokens for generation target
        num_tokens += vae_tokens

    if add_vit and vit_transform is not None and vit_patch_size is not None:
        vit_image_tensor = vit_transform(pil_img)
        vit_token_tensor = patchify(vit_image_tensor, vit_patch_size)
        vit_tokens = vit_token_tensor.shape[0]
        num_tokens += vit_tokens
        out_tokens = len(tokenizer.encode(sample_dict["output"]))
        text_tokens += out_tokens
        num_tokens += out_tokens

    sample_dict.update({
        "tokens": num_tokens,
        "text_tokens": text_tokens,
        "vae_tokens": vae_tokens,
        "vit_tokens": vit_tokens,
    })
    print(num_tokens)
    return (sample_name, sample_dict)


if __name__ == "__main__":

    import json
    from multiprocessing import Pool

    parser = ArgumentParser()
    parser.add_argument("--add_prompt", action="store_true",
                        help="Whether or not to count text tokens.")
    parser.add_argument("--add_vae", action="store_true",
                        help="Whether or not to count VAE tokens.")
    parser.add_argument("--add_vit", action="store_true",
                        help="Whether or not to count ViT tokens.")
    parser.add_argument("--tokenizer_path", type=str, required=True,
                        help="Path to text tokenizer.")
    parser.add_argument("--vae_max_image_size", type=int, default=1024)
    parser.add_argument("--vae_min_image_size", type=int, default=512)
    parser.add_argument("--vae_image_stride", type=int, default=16)
    parser.add_argument("--vae_latent_patch_size", type=int,
                        default=2, help="Square patch size for VAE latent in pixels")
    parser.add_argument("--vae_latent_downsample", type=int,
                        default=8, help="Downsampling factor for VAE latent")
    parser.add_argument("--vit_max_image_size", type=int, default=980)
    parser.add_argument("--vit_min_image_size", type=int, default=224)
    parser.add_argument("--vit_image_stride", type=int, default=14)
    parser.add_argument("--vit_patch_size", type=int,
                        default=14, help="Patch size for ViT tokenizer")
    parser.add_argument("--src_folder", type=str, required=True)
    parser.add_argument("--desc_file", type=str, required=True)

    args = parser.parse_args()

    # Build text tokenizer for Bagel, following inference scripts
    tokenizer = Qwen2Tokenizer.from_pretrained(args.tokenizer_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Build Image transformation for VAE and ViT tokenization
    # Both transforms should be compliant with dataset config YAML.
    vae_transform = ImageTransform(
        args.vae_max_image_size, args.vae_min_image_size, args.vae_image_stride)
    vit_transform = ImageTransform(
        args.vit_max_image_size, args.vit_min_image_size, args.vit_image_stride)

    # When calculate VAE tokens, we should consider latent downsampling
    vae_image_downsample = args.vae_latent_patch_size * args.vae_latent_downsample

    # Prepare parallel input arguments
    with open(os.path.join(args.src_folder, args.desc_file), "r") as f:
        samples: Dict[str, Dict[str, str]] = json.load(f)
    samples = dict(sorted(list(samples.items()), key=lambda t: t[0]))
    arguments = [(
        args.src_folder,
        sample_name,
        sample_dict,
        args.add_prompt,
        args.add_vae,
        args.add_vit,
        tokenizer,
        vae_transform if args.add_vae else None,
        vae_image_downsample if args.add_vae else None,
        vit_transform if args.add_vit else None,
        args.vit_patch_size if args.add_vit else None,
    ) for sample_name, sample_dict in samples.items()]
    with Pool(processes=16) as p:
        token_cnts = p.starmap(compute_num_tokens_per_sample, arguments)

    # Total counting
    new_dict = dict(sorted(token_cnts, key=lambda t: t[0]))
    total_tokens = sum([t[1]["tokens"] for t in token_cnts])
    text_tokens = sum([t[1]["text_tokens"] for t in token_cnts])
    vae_tokens = sum([t[1]["vae_tokens"] for t in token_cnts])
    vit_tokens = sum([t[1]["vit_tokens"] for t in token_cnts])
    print("Total tokens: ", total_tokens)
    print("Text tokens: ", text_tokens)
    print("VAE tokens: ", vae_tokens)
    print("ViT tokens: ", vit_tokens)

    # Save total counting
    with open(f"/home/lyyu/data/TubeMLLM_dataset_dev/token_count_{args.desc_file}", "w") as f:
        json.dump(new_dict, f, indent=4)
