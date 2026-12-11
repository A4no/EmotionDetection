import json
from pathlib import Path
import matplotlib.pyplot as plt

hist_path = Path(r"C:\Users\Lenovo\Desktop\emotion_detection\model\history.json")

if not hist_path.is_file():
    raise FileNotFoundError(f"History file not found: {hist_path}")

with open(hist_path, "r", encoding="utf-8") as f:
    hist = json.load(f)

if not hist:
    raise ValueError("History JSON is empty")

for metric in ("loss", "val_loss", "accuracy", "val_accuracy"):
    if metric in hist:
        plt.plot(hist[metric], label=metric)

plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training History")
plt.legend()
plt.grid(True)
plt.show()