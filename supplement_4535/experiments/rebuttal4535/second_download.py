import sys,json
from pathlib import Path
import fetch_model_fast as m
def metadata(k):
    dest=Path('weights')/k
    d=json.loads((dest/'source_files.json').read_text())
    assert d['revision']==json.loads(Path('src/seven_registry.json').read_text())[k]['revision']
    return d['repo'],d['revision'],dest,d['items']
m.get_meta=metadata
m.download(sys.argv[1])
