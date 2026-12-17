"""Publish checksums for private inputs and independent readings without transcript content."""
import hashlib,json
from prepare import ARC,HERE
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
files=[ARC/x for x in ('blind.jsonl','key.jsonl','votes.jsonl')]+[HERE/x for x in ('review.py','labels.jsonl','task99.jsonl','scores.json')]
(HERE/'manifest.json').write_text(json.dumps({f.name:digest(f) for f in files},indent=2,sort_keys=True)+'\n')
