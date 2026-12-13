import torch, json

for name in ["exp_A.pt", "exp_B.pt"]:
    p = f"checkpoints/phase9d/{name}"
    d = torch.load(p, map_location="cpu")
    print(f"=== {name} ===")
    print(f"Experiment: {d.get('experiment')}")
    print(f"Label: {d.get('label')}")
    print(f"Best Epoch: {d.get('epoch')}")
    print(f"Best Dev Macro F1: {d.get('best_dev_macro_f1'):.4f}")
    m = d.get("dev_metrics", {})
    print(f"Acc: {m.get('accuracy', 0)*100:.2f}%")
    print(f"Balanced Acc: {m.get('balanced_accuracy', 0)*100:.2f}%")
    print(f"Per-class recall: {m.get('per_class_recall')}")
    print(f"Per-class F1: {m.get('per_class_f1')}")
