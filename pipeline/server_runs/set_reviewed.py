"""Mark prompt languages as native-reviewed in question_templates.json.

    python set_reviewed.py <path>/question_templates.json hi ml --yes

Writes a timestamped backup first and changes only the "reviewed" field of the named
languages. Without --yes it prints what it would change and stops.
"""
import json
import shutil
import sys
import time
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "--yes"]
if len(args) < 2:
    raise SystemExit(__doc__)
path, langs = Path(args[0]), args[1:]
blob = json.loads(path.read_text(encoding="utf-8"))
for lang in langs:
    if lang not in blob["languages"]:
        raise SystemExit(f"{lang} has no templates in {path}")
    print(f"{lang}: reviewed {blob['languages'][lang].get('reviewed')} -> True")
if "--yes" not in sys.argv:
    raise SystemExit("dry run; add --yes to write")
backup = path.with_name(path.name + time.strftime(".bak_%Y%m%d_%H%M%S"))
shutil.copy2(path, backup)
for lang in langs:
    blob["languages"][lang]["reviewed"] = True
path.write_text(json.dumps(blob, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"written; backup at {backup}")
