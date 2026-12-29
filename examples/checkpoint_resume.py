"""Exact continuation on CPU with a full synthetic model checkpoint."""

import io
import torch

from .peft_lora import model_and_data, train_step
from riemannion_fast import riemannion_for_peft


def main():
    model, batch = model_and_data()
    opt = riemannion_for_peft(model, seed=7)
    train_step(model, opt, batch)
    stream = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, stream)
    train_step(model, opt, batch)

    stream.seek(0)
    saved = torch.load(stream, map_location="cpu", weights_only=True)
    resumed, _ = model_and_data()
    resumed.load_state_dict(saved["model"])
    new_opt = riemannion_for_peft(resumed, seed=7)
    new_opt.load_state_dict(saved["optimizer"])
    train_step(resumed, new_opt, batch)
    torch.testing.assert_close(model.state_dict(), resumed.state_dict(), rtol=0, atol=0)
    print("The next update matches exactly.")


if __name__ == "__main__":
    main()
