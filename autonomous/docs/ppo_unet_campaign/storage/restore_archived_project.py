"""List or restore exact files removed by archive reduction. No overwrite/delete."""
import argparse,json,subprocess,hashlib,shlex,base64,sys,gzip
from pathlib import Path
HERE=Path(__file__).resolve().parent
LEDGER=HERE/"archive-reduction/DELETED.jsonl"
ROOT=HERE.parents[2] if LEDGER.exists() and len(HERE.parents)>2 else Path.cwd()
REMOTE_CODE=r'''
import sys,json,base64,tarfile,subprocess,shutil
r=json.loads(base64.b64decode(sys.argv[1]))
p=r["remote"]
if not p.startswith(("/data/scratch/ccoffrant/","/home/ccoffrant/")):raise ValueError("Remote path outside owner's archive")
if r["kind"]=="file":
 with open(p,"rb") as f:shutil.copyfileobj(f,sys.stdout.buffer,8*1024*1024)
elif r["kind"]=="tar.zst":
 proc=subprocess.Popen(["zstd","-q","-dc",p],stdout=subprocess.PIPE)
 found=False
 try:
  with tarfile.open(fileobj=proc.stdout,mode="r|") as tf:
   for m in tf:
    if m.name==r["member"] and m.isfile():
     shutil.copyfileobj(tf.extractfile(m),sys.stdout.buffer,8*1024*1024)
     found=True;break
 finally:
  proc.stdout.close();proc.wait()
 if not found:raise ValueError("Archive member missing")
else:raise ValueError("Unknown recovery kind")
'''
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--catalog",type=Path,default=LEDGER,help="Deletion/recovery JSONL or JSONL.GZ catalog")
 p.add_argument("--workspace-root",type=Path,default=ROOT,help="Original workspace root for --in-place")
 p.add_argument("--contains",help="Select original path substring; default only lists")
 p.add_argument("--path",help="Select one exact original relative path")
 p.add_argument("--restore",action="store_true")
 where=p.add_mutually_exclusive_group()
 where.add_argument("--destination",type=Path,help="New output root; preserves original relative paths")
 where.add_argument("--in-place",action="store_true",help="Restore to original workspace paths; never overwrite")
 a=p.parse_args()
 opener=gzip.open if a.catalog.suffix==".gz" else open
 with opener(a.catalog,"rt",encoding="utf-8") as f: rows=[json.loads(l) for l in f]
 rows=[r for r in rows if (not a.contains or a.contains in r["relative"]) and (not a.path or a.path==r["relative"])]
 print(json.dumps({"files":len(rows),"logical_GB":sum(r["bytes"] for r in rows)/1e9}))
 if not a.restore:
  for r in rows:print(f'{r["bytes"]:>13}  {r["relative"]}')
  return
 if not (a.path or a.contains):p.error("Choose --path or --contains before restoring")
 if not (a.destination or a.in_place):p.error("Choose --destination or --in-place")
 root=(a.workspace_root if a.in_place else a.destination).resolve()
 root.mkdir(parents=True,exist_ok=True)
 for r in rows:
  dest=(root/r["relative"]).resolve()
  if not dest.is_relative_to(root):raise ValueError("Path escapes restore root")
  if dest.exists():raise FileExistsError(dest)
  dest.parent.mkdir(parents=True,exist_ok=True)
  encoded=base64.b64encode(json.dumps(r["recovery"]).encode()).decode()
  cmd=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=20",
       "-i",str(Path.home()/".ssh/jwst_christiancoffrant"),"ccoffrant@jwst-ws",
       "srun -p cpu --cpus-per-task=2 --mem=4G --time=00:15:00 --job-name=capstone-archive-restore python3 -c "+shlex.quote(REMOTE_CODE)+" "+shlex.quote(encoded)]
  tmp=dest.with_name(dest.name+".restoring")
  with tmp.open("xb") as f:
   proc=subprocess.run(cmd,stdout=f,stderr=subprocess.PIPE)
  if proc.returncode:raise RuntimeError(proc.stderr.decode(errors="replace"))
  h=hashlib.sha256()
  with tmp.open("rb") as f:
   for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
  if tmp.stat().st_size!=r["bytes"] or h.hexdigest()!=r["sha256"]:raise ValueError("Restored bytes mismatch; original not replaced")
  tmp.rename(dest)
  print("Restored and verified: "+r["relative"],flush=True)
if __name__=="__main__":main()
