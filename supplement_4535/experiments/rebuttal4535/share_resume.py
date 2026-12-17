"""Resume bounded Smol on card 0 following a voluntary yield."""
from pathlib import Path
import subprocess,time,fcntl,sys
key="smolvlm2_22b"
folder=Path("results/odd32_v1")/key
def count():return len(list(folder.glob("*.json")))
fail=0
while count()<1000 and fail<3:
    if Path("locks/pause_odd32").exists() or Path("locks/stop_shared_0").exists():break
    try:
        with open("locks/gpu0","a") as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free=int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free","--format=csv,noheader,nounits"],timeout=6))
        if free>=13924:
            before=count()
            with open("logs/share_smol0","a") as log:
                rc=subprocess.call([sys.executable,"-u","src/shared_reader.py","0",key,"odd32_v1"],stdout=log,stderr=subprocess.STDOUT)
            print(time.ctime(),rc,before,count())
            if count()>before:fail=0
            elif rc and 'Traceback' in Path('logs/share_smol0').read_text()[-1700:]:fail+=1
    except BlockingIOError:pass
    except Exception as exc:print(time.ctime(),exc)
    time.sleep(45)
