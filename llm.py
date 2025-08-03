from transformers import AutoModelForCausalLM, AutoTokenizer

_tokenizers = {}
_models = {}
 

def get_tokenizer(model_name):
    global _tokenizers
    if model_name not in _tokenizers:
        _tokenizers[model_name] = AutoTokenizer.from_pretrained(model_name)
    return _tokenizers[model_name]


def get_llm_model(model_name):
    global _models
    if model_name not in _models:
        _models[model_name] = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto"
        )
    return _models[model_name]


def generate_response(messages, model_name="Qwen/Qwen3-4B", enable_thinking=True, max_new_tokens=32768):
    tokenizer = get_tokenizer(model_name)
    model = get_llm_model(model_name)
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()

    if enable_thinking:
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = tokenizer.decode(
            output_ids[:index], skip_special_tokens=True
        ).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip(
            "\n"
        )
    else:
        thinking_content = ""
        content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
    return (
        thinking_content,
        content,
    )
