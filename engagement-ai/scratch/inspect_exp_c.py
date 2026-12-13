import torch

p = "checkpoints/phase9d/exp_C.pt"
d = torch.load(p, map_location="cpu")
print("=== exp_C.pt ===")
print("Experiment:", d.get("experiment"))
print("Label:", d.get("label"))
print("Best Epoch:", d.get("epoch"))
print(f"Best Dev Macro F1: {d.get('best_dev_macro_f1'):.4f}")
m = d.get("dev_metrics", {})
print(f"Acc: {m.get('accuracy', 0)*100:.2f}%")
print(f"Balanced Acc: {m.get('balanced_accuracy', 0)*100:.2f}%")
print("Per-class recall:", {k: round(v*100, 1) for k, v in m.get("per_class_recall", {}).items()})
print("Per-class F1:", {k: round(v*100, 1) for k, v in m.get("per_class_f1", {}).items()})
