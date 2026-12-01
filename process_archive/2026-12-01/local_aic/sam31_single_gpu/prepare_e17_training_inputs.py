"""Resolve archive paths; do not fabricate missing pseudo masks or checkpoints."""
from pathlib import Path
import argparse
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    missing=[str(f) for f in [a.base,a.initial,a.manifest] if not f.is_file()]
    entries=[]
    if a.manifest.is_file():
        for line in a.manifest.read_text().splitlines():
            if not line.strip():
                continue
            r=json.loads(line)
            if not r.get("use_for_training",True):
                continue
            if r["dataset"] not in ["test1","test2"]:
                raise ValueError(f"Unrecognized dataset {r['dataset']}")
            image_root=Path("/root/test_1/images" if r["dataset"]=="test1" else "/root/test_2/test_2/images")
            image=image_root/r["name"]
            mask=Path(r["pseudo_mask"])
            if not mask.is_absolute():
                mask=root/mask
            for f in [image,mask]:
                if not f.is_file():
                    missing.append(str(f))
            r.update(image=str(image),pseudo_mask=str(mask))
            entries.append(r)
    if missing:
        print(json.dumps({"status":"missing_inputs","missing_file_count":len(missing),"first_missing_files":missing[:8]},indent=2))
        return 2
    a.output.parent.mkdir(parents=True,exist_ok=True)
    text="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in entries)
    if a.output.exists() and a.output.read_text()!=text:
        raise FileExistsError(f"Refusing to replace a different resolved manifest: {a.output}")
    a.output.write_text(text)
    print(f"Resolved {len(entries)} pseudo records to {a.output}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
