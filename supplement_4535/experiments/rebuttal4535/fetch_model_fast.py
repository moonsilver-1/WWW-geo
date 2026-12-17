"""Download pinned HF model revision fast via ModelScope ranges with strict HF SHA-256 verification."""
import concurrent.futures as cf
import hashlib, json, os, random, shutil, sys, time
from pathlib import Path
import requests

HOME = Path(__file__).resolve().parent.parent
REG = json.loads(Path(__file__).with_name('model_registry.json').read_text())


def get_meta(key):
    info = REG[key]
    repo, rev = info['repository'], info['revision']
    for i in range(6):
        try:
            r = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true', timeout=25)
            r.raise_for_status()
            meta = r.json()
            assert meta['sha'] == rev
            target = HOME / 'weights' / key
            target.mkdir(exist_ok=True, parents=True)
            exts = ('.safetensors', '.json', '.txt', '.model', '.jinja', '.py')
            items = [f for f in meta['siblings'] if '/' not in f['rfilename'] and f['rfilename'].endswith(exts)]
            assert any(f.get('lfs') for f in items)
            (target / 'source_files.json').write_text(json.dumps(dict(repo=repo, revision=rev, items=items), indent=2))
            return repo, rev, target, items
        except Exception as exc:
            print(key, 'meta retry', i, type(exc).__name__, flush=True)
            time.sleep(min(i * 2 + 2, 20))
    raise RuntimeError(f'Failed metadata for {key}')


def verify(path, f):
    if not path.exists() or path.stat().st_size != f['size']:
        return False
    h = hashlib.sha256() if 'lfs' in f else hashlib.sha1(f"blob {f['size']}\0".encode())
    with open(path, 'rb') as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    expected = f['lfs']['sha256'] if 'lfs' in f else f['blobId']
    return h.hexdigest() == expected


def fetch_hf_single(repo, rev, target, f):
    name = f['rfilename']
    p = target / name
    if verify(p, f):
        return
    part = target / (name + '.hfpart')
    link = f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
    for i in range(12):
        try:
            start = part.stat().st_size if part.exists() else 0
            if start == f['size']:
                if verify(part, f):
                    part.replace(p)
                    print('verified_hf', name, f['size'], flush=True)
                    return
                part.unlink()
                start = 0
            headers = {'Range': f'bytes={start}-'} if start else {}
            with requests.get(link, headers=headers, timeout=(20, 90), stream=True) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    start = 0
                with open(part, 'ab' if start else 'wb') as out:
                    for b in r.iter_content(2 * 1024 * 1024):
                        out.write(b)
            assert verify(part, f), f'hash mismatch for {name}'
            part.replace(p)
            print('verified_hf', name, f['size'], flush=True)
            return
        except Exception as exc:
            print('hf retry', name, i, type(exc).__name__, flush=True)
            time.sleep(min(i * 2 + 1, 20))
    raise RuntimeError(f'HF download failed: {name}')


def fetch_ms_ranged(repo, rev, target, f):
    name = f['rfilename']
    p = target / name
    if verify(p, f):
        print('already_ok', name, flush=True)
        return
    n = f['size']
    ms_link = f'https://modelscope.cn/models/{repo}/resolve/master/{name}'
    # Probe ModelScope exact size first
    try:
        head = requests.get(ms_link, headers={'Range': 'bytes=0-0'}, timeout=15, stream=True)
        cr = head.headers.get('Content-Range', '')
        head.close()
        if head.status_code != 206 or not cr.endswith(f'/{n}'):
            print('ms_size_mismatch_fallback_hf', name, head.status_code, cr, n, flush=True)
            fetch_hf_single(repo, rev, target, f)
            return
    except Exception as exc:
        print('ms_probe_err_fallback_hf', name, type(exc).__name__, flush=True)
        fetch_hf_single(repo, rev, target, f)
        return

    seg_dir = target / 'mssegments'
    seg_dir.mkdir(exist_ok=True)
    chunk = 64 * 1024 * 1024
    starts = list(range(0, n, chunk))

    def get_seg(start):
        end = min(n, start + chunk)
        shard = seg_dir / f'{name}.{start}'
        for i in range(10):
            try:
                off = shard.stat().st_size if shard.exists() else 0
                if off == end - start:
                    return
                if off > end - start:
                    shard.unlink()
                    off = 0
                pos = start + off
                with requests.get(ms_link, headers={'Range': f'bytes={pos}-{end-1}'}, timeout=(15, 45), stream=True) as r:
                    r.raise_for_status()
                    assert r.status_code == 206 and r.headers.get('Content-Range') == f'bytes {pos}-{end-1}/{n}'
                    with open(shard, 'ab') as out:
                        for b in r.iter_content(1024 * 1024):
                            out.write(b)
                assert shard.stat().st_size == end - start
                return
            except Exception as exc:
                print('ms_seg_retry', name, start, i, type(exc).__name__, flush=True)
                time.sleep(1 + random.random() * min(2 ** i, 15))
        raise RuntimeError(f'ms segment failed {name}:{start}')

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(get_seg, s) for s in starts]
        for fut in futs:
            fut.result()

    tmp = target / (name + '.assembled')
    with open(tmp, 'wb') as out:
        for s in starts:
            shard = seg_dir / f'{name}.{s}'
            with open(shard, 'rb') as inp:
                shutil.copyfileobj(inp, out, 4 * 1024 * 1024)
    if verify(tmp, f):
        tmp.replace(p)
        for s in starts:
            shard = seg_dir / f'{name}.{s}'
            if shard.exists():
                shard.unlink()
        print('verified_ms', name, n, flush=True)
    else:
        print('ms_hash_mismatch_fallback_hf', name, flush=True)
        tmp.unlink(missing_ok=True)
        for s in starts:
            (seg_dir / f'{name}.{s}').unlink(missing_ok=True)
        fetch_hf_single(repo, rev, target, f)


def download(key):
    t0 = time.time()
    repo, rev, target, items = get_meta(key)
    small = [f for f in items if not f['rfilename'].endswith('.safetensors')]
    big = sorted([f for f in items if f['rfilename'].endswith('.safetensors')], key=lambda x: x['rfilename'])
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda f: fetch_hf_single(repo, rev, target, f), small))
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda f: fetch_ms_ranged(repo, rev, target, f), big))
    assert all(verify(target / f['rfilename'], f) for f in items), 'Final verification failed!'
    shutil.rmtree(target / 'mssegments', ignore_errors=True)
    (target / 'READY').write_text(rev)
    print(f'{key} READY in {time.time()-t0:.1f}s ({len(items)} files verified)', flush=True)


if __name__ == '__main__':
    for k in sys.argv[1:]:
        download(k)
