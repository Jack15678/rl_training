"""Make bundled S10 USD external references portable without changing physics."""
import json
from pathlib import Path
import sys

for bundle in Path("/isaac-sim/extscache").glob("omni.usd.libs-*/"):
    sys.path.insert(0, str(bundle))
from pxr import Sdf

root = Path("source/rl_training/rl_training/assets/data/S10/usd").resolve()
changes = []
for path in root.rglob("*.usd"):
    layer = Sdf.Layer.FindOrOpen(str(path))
    for old in layer.GetExternalReferences():
        if not old:
            continue
        normalized = old.replace("\\", "/")
        if len(normalized) > 2 and normalized[1] == ":" or normalized.startswith("/"):
            candidates = list(root.rglob(normalized.split("/")[-1]))
            if len(candidates) != 1:
                raise ValueError(f"Cannot uniquely resolve asset {normalized.split('/')[-1]}")
            import os
            new = os.path.relpath(candidates[0], path.parent).replace("\\", "/")
            layer.UpdateExternalReference(old, new)
            changes.append(dict(layer=str(path.relative_to(root)), old=old, new=new))
    if layer.dirty:
        layer.Save()
print(json.dumps(dict(changes=changes), indent=2))
