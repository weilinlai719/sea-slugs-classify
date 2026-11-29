from collections import Counter
from datasets import load_dataset

ds = load_dataset("sasha/australian_sea_slugs")["train"]
counts = Counter(ds["label"])
print(f"共 {len(counts)} 個類別")

mine = [
    "Atagema spongiosa", "Bullina lineata", "Hydatina amplustre",
    "Hydatina physis", "Pleurobranchus peronii", "Sebadoris fragilis",
    "Spurilla braziliana", "Tayuva lilacina", "Vayssierea felis",
]
lower = {k.lower(): (k, v) for k, v in counts.items()}
for key in ["Hydatina", "Sebadoris", "Spurilla", "Tayuva", "Vayssierea"]:
    print(key, [k for k in counts if key.lower() in k.lower()])