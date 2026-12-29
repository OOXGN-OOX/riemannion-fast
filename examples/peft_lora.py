"""Build a tiny Llama with random weights and trainable LoRA projections."""

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM
from riemannion_fast import riemannion_for_peft


def model_and_data():
    torch.manual_seed(7)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
        )
    )
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=0.0,
    )
    model = get_peft_model(base, config)
    ids = torch.randint(3, 64, (8, 24))
    return model, {"input_ids": ids, "labels": ids.clone()}


def train_step(model, opt, batch):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    loss.backward()
    opt.step()
    return loss.item()


if __name__ == "__main__":
    model, batch = model_and_data()
    optimizer = riemannion_for_peft(model, lr=1e-4, seed=7)
    print(train_step(model, optimizer, batch))
