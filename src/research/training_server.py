"""Loopback-only training API for the Vite dashboard. No training on startup.

python -m src.research.training_server --port 8765
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import urlparse

from .data import ROOT, CIRCUITS
from .env import OpenRaceEnv, EnvConfig
from .experiment import rollout
from .verified_training import REGISTRY, atomic_json, load_verified


class Service:
    def __init__(self, registry=REGISTRY):
        import torch
        torch.set_num_threads(1)
        self.registry = Path(registry)
        self.registry.mkdir(parents=True,exist_ok=True)
        self.lock = threading.RLock()
        self.process = None
        self.current = None
        # A server restart cannot resume the former process's ownership.
        pending = self.registry/'pending.json'
        if pending.exists():
            self.current = Path(json.loads(pending.read_text())['path'])

    def status(self):
        with self.lock:
            if self.current:
                path = self.current/'status.json'
                state = json.loads(path.read_text()) if path.exists() else dict(state='queued',ready=False,stage='Worker starting')
                if state['state'] in ('queued','training','evaluating'):
                    if self.process is None or self.process.poll() is not None:
                        return dict(state='failed',ready=False,stage='Worker exited or server restarted; run not adopted',runId=self.current.name)
                    return state
                if state['state']=='failed':
                    return state
            active = self.registry/'active.json'
            if not active.exists():
                return dict(state='not_trained',ready=False,stage='No verified model; saved dashboard reports are separate')
            try:
                output = Path(json.loads(active.read_text())['path'])
                _,_,descriptor = load_verified(output)
                state = json.loads((output/'status.json').read_text())
                if state['state'] != 'completed' or not state['ready']:
                    raise ValueError('Incomplete run')
                return state | dict(origin='new training' if self.process is not None and output==self.current else 'previously trained model',
                                    completedAt=descriptor['completedAt'])
            except Exception as error:
                return dict(state='failed',ready=False,stage=f'Verification failed: {error}')

    def start(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise ValueError('A training job is already running')
            name = datetime.now(timezone.utc).strftime('training-%Y%m%dT%H%M%S%fZ')
            self.current = self.registry/name
            atomic_json(self.registry/'pending.json',dict(path=str(self.current)))
            log = (self.registry/f'{name}.log').open('w',encoding='utf8')
            try:
                self.process = subprocess.Popen([sys.executable,'-u','-m','src.research.verified_training',
                                                 '--run-name',name], cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            finally:
                log.close()
            return dict(state='queued',ready=False,runId=name,stage='Worker starting')

    def prediction(self, body):
        with self.lock:
            if not self.status().get('ready'):
                raise ValueError('No verified model ready for prediction')
            output = Path(json.loads((self.registry/'active.json').read_text())['path'])
            agent,manifest,descriptor = load_verified(output)
            circuit = body.get('circuit')
            if circuit not in CIRCUITS:
                raise ValueError('Unknown circuit')
            model = manifest['models'][circuit]
            # Build all normalized inputs and recurrent context using the bundled twin.
            result,_ = rollout(OpenRaceEnv(model,EnvConfig(laps=model['totalLaps'],shaping=False)),
                               90001,agent=agent,store=True)
            return dict(runId=descriptor['runId'],checkpointSha256=descriptor['artifacts'][descriptor['checkpoint']],
                        scope='Verified policy in calibrated simulator; not a live historical-car prediction',result=result)


def handler(service):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, value):
            data = json.dumps(value,allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type','application/json')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/api/training/status':
                self.send(200,service.status())
            else:
                self.send(404,dict(error='Not found'))

        def do_POST(self):
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc not in ('localhost:3000','127.0.0.1:3000','localhost:3001','127.0.0.1:3001'):
                self.send(403,dict(error='Only local dashboard origins may submit jobs'))
                return
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 4096 or self.headers.get('Content-Type') != 'application/json':
                    raise ValueError('A small application/json body is required')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body,dict):
                    raise ValueError('Expected object')
                if self.path == '/api/training/start':
                    self.send(202,service.start())
                elif self.path == '/api/training/predict':
                    self.send(200,service.prediction(body))
                elif self.path == '/api/training/workstation/replay':
                    from .workstation import execute_replay
                    with service.lock:
                        self.send(200, execute_replay())
                elif self.path == '/api/training/workstation/pit-review':
                    from .pit_review import execute
                    with service.lock:
                        self.send(200, execute())
                elif self.path == '/api/training/workstation/bahrain-replay':
                    from .workstation import execute_bahrain_replay
                    with service.lock:
                        self.send(200, execute_bahrain_replay())
                else:
                    self.send(404,dict(error='Not found'))
            except (ValueError, KeyError) as error:
                self.send(409,dict(error=str(error)))
            except Exception as error:
                self.send(500,dict(error=str(error)))
    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1',args.port),handler(Service()))
    print(f'Training API on http://127.0.0.1:{args.port}; startup does not train',flush=True)
    server.serve_forever()
