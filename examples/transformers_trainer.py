"""Run Trainer with accumulation, a scheduler and an intermediate checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from transformers import Trainer, TrainingArguments

from riemannion_fast import riemannion_for_peft
from .peft_lora import model_and_data


def build_trainer(directory):
    model, batch = model_and_data()
    dataset = [{k: v[i] for k, v in batch.items()} for i in range(len(batch["input_ids"]))]
    args = TrainingArguments(
        output_dir=str(directory),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        max_steps=2,
        save_steps=1,
        learning_rate=1e-3,
        seed=7,
        disable_tqdm=True,
        dataloader_pin_memory=False,
    )
    optimizer = riemannion_for_peft(model, lr=args.learning_rate, seed=7, verbose=False)
    return Trainer(model=model, args=args, train_dataset=dataset, optimizers=(optimizer, None))


def main():
    with TemporaryDirectory() as root:
        first = build_trainer(Path(root) / "first")
        first.train()
        checkpoint = Path(root) / "first" / "checkpoint-1"
        assert (checkpoint / "optimizer.pt").exists()
        resumed = build_trainer(Path(root) / "resumed")
        resumed.train(resume_from_checkpoint=str(checkpoint))
        assert resumed.state.global_step == first.state.global_step == 2
        assert resumed.lr_scheduler.get_last_lr() == first.lr_scheduler.get_last_lr()
        torch.testing.assert_close(
            first.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0
        )


if __name__ == "__main__":
    main()
