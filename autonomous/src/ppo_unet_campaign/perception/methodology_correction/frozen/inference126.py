"""Portable RGB-only matched120 inference. No labels, simulator or historical model."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(image,device):
 w,h=image.size;scale=min(1920/w,1080/h);nw,nh=round(w*scale),round(h*scale);left,top=(1920-nw)//2,(1080-nh)//2
 canvas=Image.new('RGB',(1920,1080),0);canvas.paste(image.convert('RGB').resize((nw,nh),Image.Resampling.BICUBIC),(left,top));x=torch.from_numpy(np.array(canvas,dtype=np.float32)/255).permute(2,0,1)[None].to(device);return x,(left,top,nw,nh)
class Segmenter:
 def __init__(self,manifest,manifest_sha256,device='cpu'):
  self.path=Path(manifest).resolve();assert sha(self.path)==manifest_sha256;self.manifest=json.loads(self.path.read_bytes());self.device=torch.device(device);assert self.manifest['input']['contract']=='matched120_letterbox_native_logits_v1'
  for name,record in self.manifest['files'].items():
   q=Path(record['path']);assert not q.is_absolute() and '..' not in q.parts;assert sha(self.path.parent/q)==record['sha256'],name
  record=self.manifest['files']['constructor'];p=self.path.parent/record['path'];spec=importlib.util.spec_from_file_location('matched126_unet',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  self.net=module.UNet(self.manifest['architecture']);self.net.load_state_dict(torch.load(self.path.parent/self.manifest['files']['weights']['path'],map_location='cpu',weights_only=True),strict=True);self.net=self.net.float().to(self.device).eval();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 def observe(self,rgb):
  assert isinstance(rgb,np.ndarray) and rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3;h,w=rgb.shape[:2];x,box=prepare(Image.fromarray(rgb),self.device);left,top,nw,nh=box
  with torch.inference_mode():
   logits=self.net(x).float()[...,top:top+nh,left:left+nw];logits=F.interpolate(logits,size=(h,w),mode='bilinear',align_corners=False);ids=logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
  return dict(ids=ids,letterbox=list(box),native_size=[w,h],weights_sha256=self.manifest['files']['weights']['sha256'])
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--manifest-sha256',required=True);p.add_argument('--rgb',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();out=Path(a.output);assert not out.exists();torch.set_num_threads(4);start=time.monotonic();s=Segmenter(a.manifest,a.manifest_sha256,a.device);result=s.observe(np.asarray(Image.open(a.rgb).convert('RGB')));out.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(result.pop('ids')).save(out);print(json.dumps(dict(**result,prediction_sha256=sha(out),wall_seconds=time.monotonic()-start,RGB_only=True,device=a.device)))
if __name__=='__main__':main()
