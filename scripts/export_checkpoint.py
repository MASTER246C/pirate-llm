"""Export an authorized local trainer checkpoint to Candle's safetensors layout.

No download, training, remote code, pickle fallback or public upload. Only the
restricted weights_only loader is used. Publication rights remain separate.
"""
import argparse
import hashlib
import json
from pathlib import Path


def export(checkpoint, tokenizer, output):
    import torch
    from safetensors.torch import save_file
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=ck['cfg'];weights={key:value.detach().float().contiguous() for key,value in ck['model'].items()}
    out=Path(output)
    if out.exists():raise FileExistsError('output must be a fresh directory')
    out.mkdir(parents=True,exist_ok=False)
    save_file(weights,str(out/'model.safetensors'))
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    import shutil
    shutil.copyfile(tokenizer,out/'tokenizer.json')
    manifest={'format':'quarterdeck-v1','artifacts':{}}
    for path in sorted(out.iterdir()):
        h=hashlib.sha256()
        with path.open('rb') as incoming:
            for block in iter(lambda:incoming.read(1<<20),b''):h.update(block)
        manifest['artifacts'][path.name]={'bytes':path.stat().st_size,'sha256':h.hexdigest()}
    (out/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint');p.add_argument('tokenizer');p.add_argument('output')
    args=p.parse_args();print(json.dumps(export(args.checkpoint,args.tokenizer,args.output),indent=2))
