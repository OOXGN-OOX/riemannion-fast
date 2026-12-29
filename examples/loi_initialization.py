"""Initialize a tiny PEFT model using the same loss batch for every probe."""

from riemannion import loi_initialize_peft, lora_spectra
from riemannion_fast import riemannion_for_peft
from .peft_lora import model_and_data, train_step


def main():
    model, batch = model_and_data()
    model.eval()  # deterministic probes, with gradients enabled

    def backward():
        model(**batch).loss.backward()

    loi_initialize_peft(model, backward, seed=7, power_iterations=1, verbose=False)
    spectra = lora_spectra(model)
    assert len(spectra) == 4 and all((s > 0).all() for s in spectra.values())
    opt = riemannion_for_peft(model)
    print(train_step(model, opt, batch))


if __name__ == "__main__":
    main()
