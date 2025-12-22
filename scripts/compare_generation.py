import os

# Use the OS certificate store (helps on Windows/corporate networks).
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from peft import PeftModel
except Exception as e:
    raise SystemExit(f"peft import failed: {e}")

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ADAPTER_DIR = os.path.join("outputs", "qlora", "final_model")
PROMPT = "### Instruction:\nExplain what is machine learning.\n\n### Response:\n"


def _ensure_pad(tok):
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id


def _device_of(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def generate(model, tok, label: str):
    model.eval()
    if getattr(getattr(model, "config", None), "use_cache", None) is not None:
        model.config.use_cache = True

    inputs = tok(PROMPT, return_tensors="pt")
    device = _device_of(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    text = tok.decode(out[0], skip_special_tokens=True)
    print("\n" + "=" * 20 + f" {label} " + "=" * 20)
    print(text)


def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    _ensure_pad(tok)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    generate(model, tok, "BASE")

    if os.path.isdir(ADAPTER_DIR):
        ft = PeftModel.from_pretrained(model, ADAPTER_DIR)
        generate(ft, tok, "ADAPTER")
    else:
        print(f"Adapter dir not found: {ADAPTER_DIR}")


if __name__ == "__main__":
    main()
