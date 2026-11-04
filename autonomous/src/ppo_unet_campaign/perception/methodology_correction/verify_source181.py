"""Verify byte-preserved research sources; does not render, train or load weights."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('SOURCE-MANIFEST.json'));a=p.parse_args();manifest=a.manifest.resolve();d=json.loads(manifest.read_bytes());count=0
 for row in d['files']:
  q=PurePosixPath(row['path']);assert not q.is_absolute() and '..' not in q.parts;f=manifest.parent/row['path'];assert f.stat().st_size==row['bytes'];assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==row['sha256'],str(f);count+=1
 print(json.dumps(dict(source_files_verified=count,manifest_sha256=hashlib.file_digest(manifest.open('rb'),'sha256').hexdigest(),state=d['state'],no_model_or_science_execution=True)))
if __name__=='__main__':main()
