#!/usr/bin/env python3
"""Resume ArithField's OpenAlex export. Only free daily requests, 100 work IDs at a time."""
import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path
import struct
import threading
import time
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'data-local/openalex'
BATCH = 100
FIELDS = 'id,referenced_works,publication_year,cited_by_count,fwci,primary_topic'


def project_ids():
    raw = (ROOT / 'data/oa_ids.bin').read_bytes()
    ids = [i for i, in struct.iter_unpack('<Q', raw)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Missing or duplicate project IDs')
    CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(raw).hexdigest()
    stamp = CACHE / 'oa_ids.sha256'
    if stamp.exists() and stamp.read_text().strip() != digest:
        raise ValueError('oa_ids.bin changed. Move the old cache before restarting.')
    stamp.write_text(digest + '\n')
    return ids


def batch_path(i):
    return CACHE / 'batches' / f'{i:05d}.json.gz'


def work_id(url):
    if not url.startswith('https://openalex.org/W'):
        raise ValueError(f'Unexpected work ID: {url!r}')
    return int(url.rsplit('W', 1)[1])


def check(works, requested):
    returned = [work_id(w['id']) for w in works]
    if (len(returned) != len(set(returned)) or not set(returned) <= set(requested)
            or any(not isinstance(w['referenced_works'], list) for w in works)):
        raise ValueError('Unexpected IDs, duplicate records, or invalid references')


def request(conn, path, key):
    headers = {'User-Agent': 'ArithField/1.0 (https://github.com/foldablezombie/ArithField)',
               'Accept-Encoding': 'gzip'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    conn.request('GET', path, headers=headers)
    r = conn.getresponse()
    body = r.read()
    if r.getheader('Content-Encoding') == 'gzip':
        body = gzip.decompress(body)
    return r, body


def download(ids, limit, key, paced=False):
    (CACHE / 'batches').mkdir(exist_ok=True)
    count = (len(ids) + BATCH - 1) // BATCH
    todo = [i for i in range(count) if not batch_path(i).exists()]
    if not todo:
        print('All batches are already cached.')
        return
    threads = 6 if paced or not key else 20
    rate = 3.31 if paced else (24 if key else 8)
    budget = min(limit, len(todo), 10000 if key else 1000)
    if key:
        conn = http.client.HTTPSConnection('api.openalex.org', timeout=25)
        r, body = request(conn, '/rate-limit', key)
        conn.close()
        if r.status != 200:
            raise SystemExit(f'Cannot confirm free allowance (HTTP {r.status}). Check key activation.')
        info = json.loads(body)['rate_limit']
        rate = min(rate, info['per_second_limits']['all_requests'])
        remaining = float(info['daily_remaining_usd'])
        budget = min(budget, int(round(remaining * 10000, 5)))
        if float(info.get('prepaid_balance_usd', 0)) > 0:
            # Avoid any chance of falling through to prepaid on concurrent usage.
            raise SystemExit('Prepaid balance detected. Use --anonymous for free-only mode.')
    print(f'Cached {count-len(todo)}/{count} batches. Up to {budget} new batches.', flush=True)
    lock = threading.Lock()
    stop = threading.Event()
    next_request = 0.0
    state = threading.local()

    def fetch(i):
        nonlocal next_request, rate
        wanted = ids[i*BATCH:(i+1)*BATCH]
        query = urlencode(dict(filter='openalex_id:'+'|'.join(f'W{x}' for x in wanted),
                                per_page=BATCH, select=FIELDS))
        for attempt in range(7):
            while True:
                with lock:
                    delay = next_request-time.monotonic()
                    if delay <= 0:
                        next_request = time.monotonic() + 1/rate
                        break
                if stop.wait(delay):
                    return
            if stop.is_set():
                return
            try:
                if not hasattr(state, 'conn'):
                    state.conn = http.client.HTTPSConnection('api.openalex.org', timeout=45)
                r, body = request(state.conn, '/works?' + query, key)
                if r.status == 429:
                    reason = json.loads(body).get('reason')
                    delay = max(1, int(r.getheader('Retry-After', '5')))
                    if reason == 'daily_budget' or delay > 360:
                        stop.set()
                        print(f'OpenAlex limit: {reason}, retry in {delay}s', flush=True)
                        return
                    with lock:
                        if key and rate > 3.31 and reason != 'requests_per_second':
                            print(f'OpenAlex limit: {reason}. Slowing to 3.31 requests/s.', flush=True)
                            rate = 3.31
                        if delay > 5 and next_request < time.monotonic()+1:
                            print(f'OpenAlex pacing: {reason}, waiting {delay}s', flush=True)
                        next_request = max(next_request, time.monotonic()+delay)
                    continue
                if r.status >= 500:
                    raise OSError(f'HTTP {r.status}')
                if r.status != 200:
                    raise RuntimeError(f'OpenAlex returned HTTP {r.status} on batch {i}')
                obj = json.loads(body)
                works = obj['results']
                if obj['meta'].get('timed_out') or len(works) != obj['meta']['count']:
                    raise OSError('Incomplete response')
                check(works, wanted)
                break
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                state.conn.close()
                if attempt == 6:
                    raise
                print(f'Retrying batch {i} ({type(exc).__name__})', flush=True)
                if stop.wait(min(30, 2**attempt)):
                    return
        else:
            raise RuntimeError(f'Repeated rate limit on batch {i}')
        now = datetime.datetime.now(datetime.timezone.utc)
        data = dict(requested=wanted, received=now.isoformat(), works=works)
        path = batch_path(i)
        tmp = path.with_suffix('.part')
        tmp.write_bytes(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), compresslevel=2))
        tmp.replace(path)
        left = int(r.getheader('X-RateLimit-Remaining', '-1'))
        reset = now + datetime.timedelta(seconds=int(r.getheader('X-RateLimit-Reset','0')))
        if left <= 0:
            stop.set()
        return len(works), left, reset

    received = successful = 0
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        try:
            for result in pool.map(fetch, todo[:budget]):
                if result:
                    n, left, reset = result
                    received += n
                    successful += 1
                    if successful % 50 == 0 or successful in (1, budget) or left <= 0:
                        print(f'+{successful} batches, {received} works, {left} credits left, '
                              f'reset {reset:%H:%M:%S} UTC, elapsed {time.monotonic()-start:.1f}s', flush=True)
        finally:
            stop.set()
    print(f'Added {received} records in {successful} batches.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=10000, help='Max new batches per run')
    parser.add_argument('--anonymous', action='store_true', help='Ignore any configured API key')
    parser.add_argument('--paced', action='store_true', help='Respect the new-account $0.10 per 5 minutes pace from the start')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    token = ''
    if not args.anonymous:
        token = os.environ.get('OPENALEX_API_KEY', '').strip()
        keyfile = ROOT / '.openalex_key'
        if not token and keyfile.exists():
            token = keyfile.read_text().strip()
    if any(not (33 <= ord(c) <= 126) for c in token):
        parser.error('Use a single API key without spaces or line breaks')
    download(project_ids(), args.limit, token, args.paced)
