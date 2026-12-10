#!/usr/bin/env python3
"""Isolated HTTP/WebSocket regression and named-model acceptance (Python stdlib)."""
import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
import urllib.error
import application_lifecycle


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def wait_port(port, process):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'process exited: {process.returncode}')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1):
                return
        except OSError:
            time.sleep(.1)
    raise TimeoutError(f'port {port}')


def receive_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError('WebSocket closed')
    return data


def websocket(sock, port, netid):
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall((f'GET /ws/{netid} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n'
                  f'Upgrade: websocket\r\nConnection: Upgrade\r\n'
                  f'Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
    stream = sock.makefile('rb')
    status = stream.readline()
    headers = {}
    while True:
        line = stream.readline()
        if line == b'\r\n':
            break
        if not line:
            raise EOFError('incomplete upgrade')
        name, value = line.decode().split(':', 1)
        headers[name.lower()] = value.strip()
    expected = base64.b64encode(hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()).decode()
    if b' 101 ' not in status or headers.get('sec-websocket-accept') != expected:
        raise RuntimeError(f'WebSocket upgrade failed: {status!r}')
    return stream


def completion(stream, sock, netid):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        sock.settimeout(max(.001, deadline - time.monotonic()))
        first, second = receive_exact(stream, 2)
        length = second & 127
        if length == 126:
            length = struct.unpack('!H', receive_exact(stream, 2))[0]
        elif length == 127:
            length = struct.unpack('!Q', receive_exact(stream, 8))[0]
        if second & 128 or length > 16 * 1024 * 1024 or not first & 128:
            raise RuntimeError('unexpected WebSocket frame')
        payload = receive_exact(stream, length)
        if first & 15 != 1:
            raise RuntimeError('unexpected non-text WebSocket frame')
        packet = json.loads(payload)
        if packet.get('netID') == netid and packet.get('packetType') in (107, 108):
            return packet
    raise TimeoutError('completion callback')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('client', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--verify-backend', action='store_true',
                        help='Require engine backend diagnostics and cross-backend continuation')
    args = parser.parse_args()
    engine, client = (p.resolve(strict=True) for p in (args.engine, args.client))
    redis = shutil.which('redis-server')
    if not redis:
        raise RuntimeError('redis-server is required')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('0.0.0.0', 2122))
    with tempfile.TemporaryDirectory(prefix='nnsd-client-acceptance-') as directory:
        root = Path(directory)
        data = root / 'data'
        data.mkdir()
        audit_dir = data / 'search-audit'
        audit_dir.mkdir()
        local_client = root / 'nnsd_client'
        shutil.copy2(client, local_client)
        (root / 'nnsd.conf').write_text('runAsDaemon=false\n')
        rows = [(i/17, (i%3)/3, i/19, i*i/289) for i in range(1, 18)]
        (data / 'train.csv').write_text(''.join(','.join(map(str, r))+'\n' for r in rows))
        (data / 'changed.csv').write_text((data / 'train.csv').read_text().replace('0.058823529411764705', '0.06', 1))
        (data / 'run.csv').write_text(''.join(','.join(map(str, r[2:]))+'\n' for r in rows))
        http_port, redis_port = free_port(), free_port()
        while redis_port == http_port:
            redis_port = free_port()
        env = os.environ.copy()
        if args.backend == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        env.update(NNSD_SERVER_HOSTS='127.0.0.1', NNSD_SERVER_PORT='2122',
                   NNSD_LISTEN_PORT='0', NNSD_HTTP_PORT=str(http_port),
                   NNSD_LOCAL_INTERFACE='lo', NNSD_MOUNT_POINT=str(data),
                   NNSD_UI_ENABLED='false', NNSD_TLS_ENABLED='false',
                   NNSD_REDIS_HOST='127.0.0.1', NNSD_REDIS_PORT=str(redis_port),
                   NNSD_REDIS_STREAM='acceptance', NNSD_REDIS_GROUP='acceptance')
        env['NNSD_SEARCH_AUDIT_DIR'] = str(audit_dir)
        processes = []
        backend = args.backend
        engine_log = Path('/opt/neural/logs/nns.log')
        def log_positions():
            paths = (engine_log, root/'engine.log')
            return [(path, path.stat().st_size if path.exists() else 0) for path in paths]
        def log_since(positions):
            messages = []
            for path, offset in positions:
                if path.exists():
                    with path.open('rb') as stream:
                        stream.seek(offset)
                        messages.append(stream.read().decode(errors='replace'))
            return '\n'.join(messages)
        def verify_training(positions, netid, epochs):
            messages = log_since(positions)
            initialized = 'CUDA GPU context initialized' in messages
            fallback = 'falling back to CPU path' in messages
            finish = f'TRAIN FINISH netID={netid} passes={epochs} '
            if finish not in messages or (backend == 'cuda' and (not initialized or fallback)) or (backend == 'cpu' and (initialized or not fallback)):
                raise AssertionError(('backend evidence', backend, netid, messages[-6000:]))
            print(f'{backend}: training backend confirmed for netID={netid}, passes={epochs}', flush=True)

        def start(name, command, port):
            with (root / (name + '.log')).open('wb') as log:
                process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=log)
            processes.append(process)
            wait_port(port, process)
            return process
        def request(path, body=None, method=None):
            req = urllib.request.Request(f'http://127.0.0.1:{http_port}/api/{path}',
                data=None if body is None else json.dumps(body).encode(),
                headers={'Content-Type': 'application/json'}, method=method)
            try:
                with urllib.request.urlopen(req, timeout=75) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, json.load(error)
        netid = 1000
        def job(path, body, rejected=False, epochs=None):
            nonlocal netid
            netid += 1
            positions = log_positions() if args.verify_backend and epochs is not None and not rejected else None
            with socket.create_connection(('127.0.0.1', http_port), timeout=10) as sock:
                with websocket(sock, http_port, netid) as stream:
                    # Ensure onopen has registered the subscriber before dispatch.
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        status, networks = request('networks')
                        if status == 200 and any(n['netID'] == netid and n['wsClients'] for n in networks):
                            break
                        time.sleep(.05)
                    else:
                        raise TimeoutError('WebSocket registration')
                    status, ack = request(path, dict(body, netID=netid))
                    if rejected and status == 500 and ack.get('ccode') == 8:
                        return
                    if status != 200 or ack.get('ccode') != 0:
                        raise AssertionError((path, status, ack))
                    packet = completion(stream, sock, netid)
                    if rejected:
                        if packet['packetType'] != 107 or not packet.get('ccode'):
                            raise AssertionError(('expected rejection', packet))
                    elif packet['packetType'] != 108 or packet.get('ccode') != 0:
                        raise AssertionError(packet)
                    if epochs is not None and packet.get('numberOfPasses') != epochs:
                        raise AssertionError(('epoch count', packet))
                    if positions is not None:
                        verify_training(positions, netid, epochs)
                    return packet
        def invalid(path, body):
            status, response = request(path, body)
            if status != 400:
                raise AssertionError((path, status, response))
        try:
            start('redis', [redis, '--bind', '127.0.0.1', '--port', str(redis_port), '--save', '', '--appendonly', 'no'], redis_port)
            engine_command = [str(engine), '-config', str(root/'nnsd.conf'), '-mountPoint', str(data), '-networkInterface', 'lo', '-restPort', '0']
            engine_process = start('engine', engine_command, 2122)
            client_process = start('client', [str(local_client)], http_port)
            base = dict(neurons=[2,4,2], infile='/train.csv', mtxfile='/model.mtx', outfile='/train-out.csv', stsfile='/stats.csv', groundTruthFirst=True, categoricalOutput=False, maxEpochs=2, trainingTimeout=30)
            train = dict(base, outputTolerances=[0.0, 0.25], trainingSuccessPercentage=100)
            for tolerances in (None, [0.1], [-1, 0.2]):
                bad = dict(base)
                if tolerances is not None:
                    bad['outputTolerances'] = tolerances
                invalid('train', bad)
            job('train', train, epochs=2)
            matrix = data/'model.mtx'
            original = matrix.read_bytes()
            test = dict(base, outfile='/test-out.csv', failedfactsfile='/failed.csv', netID=999)
            invalid('test', dict(test, outputTolerances=[1,1]))
            job('test', test)
            if matrix.read_bytes() != original:
                raise AssertionError('TEST modified matrix')
            continuation = dict(base, maxEpochs=4)
            invalid('continue-training', dict(continuation, outputTolerances=[1,1]))
            job('continue-training', continuation, epochs=4)
            resumed = matrix.read_bytes()
            job('continue-training', dict(continuation, infile='/changed.csv', maxEpochs=5), rejected=True)
            if matrix.read_bytes() != resumed:
                raise AssertionError('rejected continuation modified matrix')
            job('train', train, epochs=2)
            if (data/'model.mtx.bak').read_bytes() != resumed:
                raise AssertionError('TRAIN backup mismatch')
            job('run', dict(infile='/run.csv', mtxfile='/model.mtx', outfile='/run-out.csv', categoricalOutput=False))
            with (data/'run-out.csv').open() as file:
                result = list(csv.reader(file))
            if result[0] != ['Input0','Input1','Output0','Output1'] or len(result) != len(rows)+1 or any(len(r)!=4 or not all(math.isfinite(float(v)) for v in r) for r in result[1:]):
                raise AssertionError('invalid RUN output')
            print(f'{args.backend}: HTTP regression lifecycle passed (backend execution not independently verified)')
            # Constant regression targets make original-domain scaling testable
            # without depending on convergence of a randomly initialized network.
            cases = [('binary', True, 1), ('multiclass', True, 3),
                     ('scalar', False, 1), ('vector', False, 2)]
            inputs = [[0.1, 0.2], [0.8, 0.4], [0.3, 0.9]]
            targets = [125.0, -37.0]
            def model_request(name, operation, body, expected=200):
                status, response = request(f'models/{name}/{operation}', body)
                if status != expected:
                    raise AssertionError((name, operation, status, response))
                return response
            def registry():
                status, entries = request('models')
                if status != 200:
                    raise AssertionError((status, entries))
                return {entry['name']: entry for entry in entries}
            def predict(name, categorical, outputs):
                response = model_request(name, 'predict', {'rows': inputs})
                predictions = response['predictions']
                if response['model'] != name or len(predictions) != len(inputs):
                    raise AssertionError(response)
                for prediction in predictions:
                    if categorical:
                        label = prediction.get('class')
                        if set(prediction) != {'class'} or type(label) is not int or not 0 <= label < max(2, outputs):
                            raise AssertionError(prediction)
                    else:
                        key = 'value' if outputs == 1 else 'values'
                        if set(prediction) != {key}:
                            raise AssertionError(prediction)
                        values = [prediction[key]] if outputs == 1 else prediction[key]
                        if len(values) != outputs or any(not math.isfinite(v) or abs(v-t) > 5.0 for v,t in zip(values, targets)):
                            raise AssertionError(('original-domain output', prediction))
                return predictions
            snapshots = {}
            for name, categorical, outputs in cases:
                filename = name + '.csv'
                with (data / filename).open('w') as file:
                    writer = csv.writer(file)
                    for i in range(18):
                        labels = [i % max(2, outputs)] if categorical else targets[:outputs]
                        writer.writerow(labels + [i/18, (i%5)/5])
                body = dict(infile='/' + filename, neurons=[2,4,outputs],
                            categorical=categorical, groundTruthFirst=True,
                            maxEpochs=2, timeout=30, trainingSuccessPercentage=100)
                if not categorical:
                    body['outputTolerances'] = [0.0, 0.25][:outputs]
                else:
                    model_request(name, 'train', dict(body, outputTolerances=[1]*outputs), 400)
                    model_request(name, 'predict', {'rows': inputs}, 409)
                ack = model_request(name, 'train', body)
                # Named training allocates its own netID. The registry is published
                # on successful completion, so poll it instead of racing callbacks.
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    entry = registry().get(name, {})
                    if entry.get('trained'):
                        break
                    time.sleep(.05)
                else:
                    raise AssertionError(('named training did not complete', name, ack))
                if entry['categorical'] != categorical or entry['inputDim'] != 2:
                    raise AssertionError(entry)
                matrix = data / 'models' / (name + '.mtx')
                original = matrix.read_bytes()
                first = predict(name, categorical, outputs)
                for bad_rows in ([], [[1]], [[1,2,3]], [[1,None]], [[1,'NaN']]):
                    model_request(name, 'predict', {'rows': bad_rows}, 400)
                if predict(name, categorical, outputs) != first or matrix.read_bytes() != original:
                    raise AssertionError(('repeat prediction or matrix integrity', name))
                snapshots[name] = (original, first)
                print(f'{args.backend}: named model {name} passed')
            client_process.terminate()
            client_process.wait(timeout=10)
            client_process = start('client-restarted', [str(local_client)], http_port)
            for name, categorical, outputs in cases:
                if not registry().get(name, {}).get('trained'):
                    raise AssertionError(('registry persistence', name))
                original, first = snapshots[name]
                if predict(name, categorical, outputs) != first or (data/'models'/(name+'.mtx')).read_bytes() != original:
                    raise AssertionError(('prediction after restart', name))
            print(f'{args.backend}: named-model acceptance passed (backend execution not independently verified)')
            # Search events are not replayed for late WebSocket subscribers.
            # Poll the anchor lifetime and independently TEST the installed matrix.
            def search(name, body):
                positions = log_positions()
                client_log = root / 'client-restarted.log'
                offset = client_log.stat().st_size
                ack = model_request(name, 'train', body)
                if not ack.get('searching') or ack['trials'] != 4:
                    raise AssertionError(ack)
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    status, networks = request('networks')
                    if status != 200:
                        raise AssertionError((status, networks))
                    if not any(n['netID'] == ack['netID'] for n in networks):
                        break
                    time.sleep(.05)
                else:
                    raise TimeoutError(('search completion', name, ack))
                with client_log.open('rb') as stream:
                    stream.seek(offset)
                    lines = stream.read().decode(errors='replace').splitlines()
                records = [json.loads(line.split('[search-audit] ', 1)[1])
                           for line in lines if '[search-audit] {' in line]
                records = [r for r in records if r['anchor'] == ack['netID']]
                if sorted(r['trial'] for r in records) != list(range(4)):
                    raise AssertionError(('missing or duplicate trial results', records))
                if args.verify_backend:
                    messages = log_since(positions)
                    finishes = list(re.finditer(r'TRAIN FINISH netID=(\d+) passes=(\d+) [^\n]*', messages))
                    if len(finishes) != 4 or len({m[1] for m in finishes}) != 4:
                        raise AssertionError(('search training completions', messages[-6000:]))
                    previous = 0
                    for match in finishes:
                        segment = messages[previous:match.end()]
                        initialized = 'CUDA GPU context initialized' in segment
                        fallback = 'falling back to CPU path' in segment
                        if (backend == 'cuda' and (not initialized or fallback)) or (backend == 'cpu' and (initialized or not fallback)):
                            raise AssertionError(('search backend evidence', backend, match[1], segment))
                        previous = match.end()
                return ack['netID'], records

            def audit_trials(anchor, records, categorical, val_file, matrix, entry, expect_success):
                # Matrix v7 ends with native int tolerance count and double tolerances.
                # Check the actual persisted bytes, not the request configuration.
                expected = [] if categorical else [0.0, 0.25]
                tail = struct.pack('=i' + 'd'*len(expected), len(expected), *expected)
                scores = []
                for record in records:
                    trial = record['trial']
                    snapshot = audit_dir / f'{anchor}-{trial}.mtx'
                    raw = snapshot.read_bytes()
                    task, layers = struct.unpack_from('=2i', raw, 24)
                    neurons = struct.unpack_from('=8i', raw, 32)[:layers]
                    adam = struct.unpack_from('=i', raw, 64)[0]
                    if not 2 <= layers <= 8 or any(n <= 0 for n in neurons) or adam not in (0, 1):
                        raise AssertionError(('invalid trial matrix dimensions', snapshot))
                    weights = sum((a+1)*b for a, b in zip(neurons, neurons[1:]))
                    # Fields are written separately without struct padding.
                    header_size = 104 + struct.calcsize('@l')
                    tolerance_offset = header_size + 4*weights*(2+2*adam) + 16*(neurons[0]+neurons[-1])
                    if raw[:8] != b'NNSD\x00\x00\x00\x07' or task != (1 if categorical else 0) or raw[tolerance_offset:] != tail:
                        raise AssertionError(('persisted trial task/tolerances', snapshot))
                    if record['success'] != expect_success:
                        raise AssertionError(('trial validation outcome', record))
                    if expect_success:
                        packet = job('test', dict(infile=val_file,
                            mtxfile='/search-audit/'+snapshot.name,
                            outfile='/audit-pred.csv', stsfile='/audit-stats.csv',
                            failedfactsfile='/audit-failed.csv', groundTruthFirst=True,
                            categoricalOutput=categorical))
                        score = packet['percentFactsCorrect']
                        if not math.isclose(score, record['score'], abs_tol=1e-4):
                            raise AssertionError(('trial validation score', record, packet))
                        scores.append((score, raw))
                if expect_success:
                    best = max(score for score, _ in scores)
                    if not math.isclose(best, entry['lastAccuracy'], abs_tol=1e-4) or not any(
                            math.isclose(score, best, abs_tol=1e-4) and raw == matrix.read_bytes()
                            for score, raw in scores):
                        raise AssertionError(('installed matrix is not a highest-scoring trial', entry))
                for snapshot in audit_dir.glob(f'{anchor}-*.mtx'):
                    snapshot.unlink()


            for name, categorical, outputs in [('search_binary', True, 1),
                                                ('search_vector', False, 2)]:
                train_file = '/'+name+'-train.csv'
                val_file = '/'+name+'-val.csv'
                for filename, count, offset in [(train_file, 18, 0), (val_file, 7, 19)]:
                    with (data / filename[1:]).open('w') as file:
                        writer = csv.writer(file)
                        for i in range(offset, offset+count):
                            labels = [i % 2] if categorical else targets[:outputs]
                            writer.writerow(labels + [i/30, (i%5)/5])
                body = dict(infile=train_file, validationFile=val_file,
                            autoSearch=True, maxTrials=4, categorical=categorical,
                            groundTruthFirst=True, maxEpochs=2, timeout=30,
                            trainingSuccessPercentage=100)
                # Allow the search to choose architectures and activation functions.
                if not categorical:
                    body['outputTolerances'] = [0.0, 0.25]
                else:
                    model_request(name, 'train', dict(body, outputTolerances=[1]), 400)
                anchor, records = search(name, body)
                entry = registry()[name]
                if not entry['trained'] or entry['categorical'] != categorical or entry['inputDim'] != 2:
                    raise AssertionError(entry)
                persisted = next(e for e in json.loads((root/'models.json').read_text()) if e['name'] == name)
                arch = persisted['neurons']
                if arch not in ([2,8,outputs], [2,outputs]):
                    raise AssertionError(('winning architecture', persisted))
                matrix = data/'models'/(name+'.mtx')
                original = matrix.read_bytes()
                audit_trials(anchor, records, categorical, val_file, matrix, entry, True)
                if list(matrix.parent.glob(name+'_search_*.mtx')):
                    raise AssertionError(('trial matrices not cleaned', name))
                packet = job('test', dict(infile=val_file, mtxfile='/models/'+name+'.mtx',
                             outfile='/'+name+'-verify.csv', stsfile='/'+name+'-verify-stats.csv',
                             failedfactsfile='/'+name+'-verify-failed.csv',
                             groundTruthFirst=True, categoricalOutput=categorical))
                if not math.isclose(packet['percentFactsCorrect'], entry['lastAccuracy'], abs_tol=1e-4):
                    raise AssertionError(('installed matrix validation score', packet, entry))
                first = predict(name, categorical, outputs)
                # A missing validation file must disqualify every trial, leaving
                # the previous winning model and its metadata intact.
                anchor, records = search(name, dict(body, validationFile='/missing-validation.csv'))
                audit_trials(anchor, records, categorical, val_file, matrix, entry, False)
                if registry()[name] != entry or matrix.read_bytes() != original:
                    raise AssertionError(('failed search changed existing model', name))
                if predict(name, categorical, outputs) != first:
                    raise AssertionError(('prediction changed after failed search', name))
                if list(matrix.parent.glob(name+'_search_*.mtx')):
                    raise AssertionError(('failed trial matrices not cleaned', name))
                print(f'{args.backend}: hyperparameter search {name} passed')
            print(f"{args.backend}: hyperparameter search audit passed (backend diagnostics {'checked' if args.verify_backend else 'not checked'})")

            def restart_application_client():
                nonlocal client_process
                client_process.terminate()
                client_process.wait(timeout=10)
                client_process = start('application-restarted', [str(local_client)], http_port)

            application_lifecycle.run(request, data, root, restart_application_client,
                                      audit_trials, search)

            if args.verify_backend:
                # TEST and RUN are host paths in milestone 3. Compare the same
                # checkpoint before any training changes it, then resume across
                # both backend boundaries without resetting the epoch count.
                checkpoint = data/'cross.mtx'
                shutil.copyfile(data/'model.mtx', checkpoint)
                cross = dict(base, mtxfile='/cross.mtx')
                def cross_run():
                    before = checkpoint.read_bytes()
                    job('run', dict(infile='/run.csv', mtxfile='/cross.mtx',
                                    outfile='/cross-run.csv', categoricalOutput=False))
                    if checkpoint.read_bytes() != before:
                        raise AssertionError('cross-backend RUN modified checkpoint')
                    with (data/'cross-run.csv').open() as file:
                        return list(csv.reader(file))
                def switch_engine(target):
                    nonlocal engine_process, backend
                    engine_process.terminate()
                    engine_process.wait(timeout=10)
                    processes.remove(engine_process)
                    backend = target
                    if target == 'cpu':
                        env['CUDA_VISIBLE_DEVICES'] = ''
                    else:
                        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
                        if visible:
                            env['CUDA_VISIBLE_DEVICES'] = visible
                        else:
                            env.pop('CUDA_VISIBLE_DEVICES', None)
                    engine_process = start('engine', engine_command, 2122)
                initial = cross_run()
                other = 'cuda' if backend == 'cpu' else 'cpu'
                switch_engine(other)
                actual = cross_run()
                if initial[0] != actual[0] or len(initial) != len(actual) or any(
                        len(a) != len(b) or not all(math.isclose(float(x), float(y), rel_tol=1e-5, abs_tol=1e-6)
                        for x, y in zip(a, b)) for a, b in zip(initial[1:], actual[1:])):
                    raise AssertionError('same-checkpoint RUN mismatch after backend switch')
                job('continue-training', dict(cross, maxEpochs=4), epochs=4)
                switch_engine(args.backend)
                job('continue-training', dict(cross, maxEpochs=6), epochs=6)
                before = checkpoint.read_bytes()
                job('test', dict(cross, outfile='/cross-test.csv', failedfactsfile='/cross-failed.csv'))
                if checkpoint.read_bytes() != before:
                    raise AssertionError('cross-backend TEST modified checkpoint')
                cross_run()
                print(f'{args.backend}: cross-backend continuation and same-checkpoint inference passed')

        except Exception:
            for log in root.glob('*.log'):
                print(f'--- {log.name} ---\n{log.read_text(errors="replace")[-12000:]}')
            raise
        finally:
            for process in reversed(processes):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    main()
