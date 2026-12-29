"""Offline integration checks using PEFT, Transformers and Accelerate."""

import pytest
import torch

pytestmark = pytest.mark.integration
pytest.importorskip("peft")
pytest.importorskip("transformers")


def test_peft_updates_only_trainable_factors():
    from examples.peft_lora import model_and_data, train_step
    from riemannion_fast import riemannion_for_peft

    model, batch = model_and_data()
    opt = riemannion_for_peft(model, seed=7, verbose=False)
    old = {n: p.detach().clone() for n, p in model.named_parameters()}
    train_step(model, opt, batch)
    for name, p in model.named_parameters():
        assert (not torch.equal(old[name], p)) == p.requires_grad


def test_checkpoint():
    from examples.checkpoint_resume import main

    main()


def test_loi():
    from examples.loi_initialization import main

    main()


def test_trainer_resume():
    from examples.transformers_trainer import main

    main()
