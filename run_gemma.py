#!/usr/bin/env python3
"""Run a Gemma 4 E4B inference benchmark inside a Google Colab runtime."""
import argparse
import json
import os
import subprocess
import sys
import time


def install_runtime_dependencies():
    packages = [
        "transformers>=5.10.1",
        "accelerate>=1.6.0",
        "bitsandbytes>=0.46.0",
        "sentencepiece",
    ]
    print("[setup] Installing inference dependencies in the Colab VM...", flush=True)
    print("[setup] Pip progress will be shown below.", flush=True)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-U",
        "--progress-bar=on", *packages
    ])
    print("[setup] Dependencies installed successfully.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=int(os.getenv("COLAB_MAX_NEW_TOKENS", "128")))
    parser.add_argument("--prompt", default=os.getenv(
        "COLAB_PROMPT",
        "اشرح باختصار كيف تعمل شبكات الحاسوب، مع مثال بسيط."
    ))
    args = parser.parse_args()

    if not 1 <= args.max_new_tokens <= 512:
        raise SystemExit("--max-new-tokens must be between 1 and 512")

    install_runtime_dependencies()

    import torch
    from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig, TextStreamer

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU was assigned by Colab. Check GPU availability in your Colab account.")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[hardware] {gpu_name}", flush=True)
    print("[model] google/gemma-4-E4B-it (4-bit NF4)", flush=True)
    print("[model] Downloading model and loading it; first run can take a while...", flush=True)

    model_id = "google/gemma-4-E4B-it"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        quantization_config=quantization,
        device_map="auto",
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print("[model] Ready. Starting Arabic prompt benchmark...", flush=True)

    messages = [{"role": "user", "content": [{"type": "text", "text": args.prompt}]}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) if hasattr(value, "to") else value
              for key, value in inputs.items()}
    input_tokens = int(inputs["input_ids"].shape[-1])

    streamer = TextStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
    print("\n[generated text begins]", flush=True)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            streamer=streamer,
        )
    elapsed = time.perf_counter() - started
    generated_tokens = max(0, int(output.shape[-1]) - input_tokens)
    tokens_per_second = generated_tokens / elapsed if elapsed > 0 else 0.0
    answer = processor.tokenizer.decode(
        output[0][input_tokens:],
        skip_special_tokens=True,
    )

    result = {
        "model": model_id,
        "gpu": gpu_name,
        "quantization": "4-bit NF4",
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "generation_seconds": round(elapsed, 3),
        "tokens_per_second": round(tokens_per_second, 3),
        "max_new_tokens": args.max_new_tokens,
        "prompt": args.prompt,
        "answer": answer,
        "torch_version": torch.__version__,
    }
    print("\n[benchmark]", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
