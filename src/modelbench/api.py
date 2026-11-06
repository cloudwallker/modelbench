"""Loopback-only task API; requests cannot name a dataset file or output path."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .models import RunConfig, Sample
from .datasets import strict_json_loads
from .reporting import render_html
from .service import Service


class LocalRequestBoundary:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = {k.lower(): v.decode('latin-1') for k, v in scope.get('headers', [])}
        host = headers.get(b'host', '')
        try:
            hostname = urlsplit('http://' + host).hostname
            origin = headers.get(b'origin')
            safe = hostname in {'localhost', '127.0.0.1', '::1'} and (
                not origin or urlsplit(origin).netloc == host and urlsplit(origin).scheme == 'http')
        except ValueError:
            safe = False
        if not safe:
            return await JSONResponse({'error': 'local_origin_required'}, 403)(scope, receive, send)
        if scope['method'] == 'POST':
            if headers.get(b'content-type', '').split(';')[0].lower() != 'application/json':
                return await JSONResponse({'error': 'application_json_required'}, 415)(scope, receive, send)
            body = bytearray()
            try:
                async with asyncio.timeout(10):
                    while True:
                        message = await receive()
                        if message['type'] == 'http.disconnect':
                            return
                        body.extend(message.get('body', b''))
                        if len(body) > 1024 * 1024:
                            return await JSONResponse({'error': 'body_too_large'}, 413)(scope, receive, send)
                        if not message.get('more_body'):
                            break
            except TimeoutError:
                return await JSONResponse({'error': 'body_timeout'}, 408)(scope, receive, send)
            consumed = False
            original_receive = receive
            async def buffered():
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                return await original_receive()
            receive = buffered
        await self.app(scope, receive, send)


def create_app(database: Path, inference_url='http://127.0.0.1:8000/v1'):
    service = Service(database)
    slots = threading.BoundedSemaphore(8)

    @asynccontextmanager
    async def lifespan(app):
        app.state.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='modelbench')
        try:
            yield
        finally:
            # Finish admitted jobs; no daemon worker writes after process shutdown.
            await asyncio.to_thread(app.state.pool.shutdown, wait=True)

    app = FastAPI(title='ModelBench local API', lifespan=lifespan)
    app.add_middleware(LocalRequestBoundary)
    app.state.service = service
    app.state.slots = slots

    @app.get('/healthz')
    def health():
        return {'status': 'ok', 'scope': 'local-only'}

    @app.get('/api/runs')
    def runs():
        return service.store.list_runs()

    @app.post('/api/runs', status_code=202)
    async def submit(request: Request):
        try:
            value = strict_json_loads((await request.body()).decode('utf-8'))
            if not isinstance(value, dict) or set(value) - {'samples', 'config'}:
                raise ValueError()
            raw_samples = value.get('samples')
            if not isinstance(raw_samples, list) or not 1 <= len(raw_samples) <= 1000:
                raise ValueError()
            samples = [Sample.from_dict(item) for item in raw_samples]
            config = RunConfig.from_dict(value.get('config', {}))
            if config.base_url.rstrip('/') != inference_url.rstrip('/'):
                raise ValueError()
            # Model filesystem access is intentionally available only through CLI.
            if config.backend == 'transformers':
                raise ValueError()
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError, OverflowError):
            raise HTTPException(422, 'Invalid samples or configuration') from None
        def admit():
            if not slots.acquire(blocking=False):
                raise HTTPException(429, 'Local task queue is full')
            try:
                run_id = service.create(config, samples)
                def work():
                    try:
                        service.run(run_id)
                    finally:
                        slots.release()
                app.state.pool.submit(work)
                return run_id
            except (ValueError, TypeError):
                slots.release()
                raise HTTPException(422, 'Invalid dataset') from None
            except Exception:
                slots.release()
                raise HTTPException(503, 'Task admission failed') from None
        # Client cancellation cannot interrupt the create-and-enqueue handoff.
        run_id = await asyncio.shield(asyncio.to_thread(admit))
        return {'run_id': run_id, 'status': 'pending', 'location': '/api/runs/' + run_id}

    @app.get('/api/runs/{run_id}')
    def get_run(run_id: str):
        try:
            return service.summary(run_id)
        except (KeyError, ValueError):
            raise HTTPException(404, 'Run not found') from None

    @app.get('/api/runs/{run_id}/report', response_class=HTMLResponse)
    def report(run_id: str):
        try:
            summary, rows = service.snapshot(run_id)
        except (KeyError, ValueError):
            raise HTTPException(404, 'Run not found') from None
        return HTMLResponse(render_html(summary, rows))

    return app
