"""Train the baseline CNN once (3 epochs, seed 42) and export it to ONNX.
Kept separate so that timing scripts never include training/loading warm-up."""
import torch

from common import CKPT, ONNX_PATH, SmallCNN, load_data, set_seed, setup, train


def main() -> None:
    setup()
    set_seed()
    xtr, ytr = load_data(True)
    xte, yte = load_data(False)
    model = train(SmallCNN(), xtr, ytr)
    with torch.no_grad():
        acc = (model(xte).argmax(1) == yte).float().mean().item()
    print(f"baseline test accuracy: {acc:.4f}")
    torch.save(model.state_dict(), CKPT)
    torch.onnx.export(
        model, torch.zeros(1, 1, 28, 28), str(ONNX_PATH),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
    )
    print("saved", CKPT, ONNX_PATH)


if __name__ == "__main__":
    main()
