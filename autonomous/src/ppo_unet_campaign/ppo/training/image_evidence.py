"""Lossless PyTorch evidence serialization, with exclusive new-file writes."""
import gzip
import lzma
from pathlib import Path
import torch

def save_torch(path,value,compresslevel=3):
    path=Path(path)
    with path.open('xb') as raw:
        if path.suffix=='.gz':
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=compresslevel,mtime=0) as stream:torch.save(value,stream)
        elif path.suffix=='.xz':
            with lzma.LZMAFile(raw,mode='wb',format=lzma.FORMAT_XZ,preset=3) as stream:torch.save(value,stream)
        else:torch.save(value,raw)

def load_torch(path,map_location='cpu'):
    path=Path(path)
    if path.suffix=='.gz':
        with gzip.open(path,'rb') as stream:return torch.load(stream,map_location=map_location,weights_only=False)
    if path.suffix=='.xz':
        with lzma.open(path,'rb') as stream:return torch.load(stream,map_location=map_location,weights_only=False)
    return torch.load(path,map_location=map_location,weights_only=False)
