"""Only enter adaptation after the dispatcher's entire lane has finished."""
import json,time,sys,os
from pathlib import Path
from research.ns02.bench import free
from research.ns02.tasks import main

if __name__=='__main__':
    i=int(os.environ['CUDA_VISIBLE_DEVICES'])
    lane=json.loads(Path(__file__).with_name('actual.json').read_text())['lanes'][i]
    while not (all((Path('runs')/tag/'complete.json').is_file() for tag in lane) and i in free()):
        time.sleep(120)
    main(sys.argv[1])
