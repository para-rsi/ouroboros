import json
from pathlib import Path
from dataclasses import is_dataclass,asdict
def encode(value):
 if isinstance(value,Path):return str(value)
 if is_dataclass(value):return asdict(value)
 raise TypeError(type(value).__name__)
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,default=encode,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def load(path):return json.loads(Path(path).read_text())
