import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# BASE_MODEL = "Qwen/Qwen3-0.6B"
# ADAPTER_PATH = "./adapter/content_06b/tunsi_qwen3_06b_lora"
BASE_MODEL = "Qwen/Qwen3-4B"
ADAPTER_PATH = "./adapter/content_4b/tunsi_qwen3_4b_lora"


print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

print("Model ready!")

def translate(text):
    messages = [
        {
            "role": "user",
            "content": f"Translate this English sentence into Tunisian Darija: {text}"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(generated, skip_special_tokens=True)


while True:
    text = input("\nEnglish (or 'exit'): ")

    if text.lower() == "exit":
        break

    print("Darija:", translate(text))
