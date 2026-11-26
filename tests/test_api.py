import tempfile
import unittest
import asyncio
import threading
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from modelbench.api import create_app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.client = TestClient(create_app(Path(self.tmp.name) / 'runs.db'), base_url='http://localhost')
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.tmp.cleanup()

    def test_submit_poll_and_report(self):
        response = self.client.post('/api/runs', json={'samples': [
            {'id': 'a', 'prompt': 'Echo: OK', 'expected': 'OK'}]})
        self.assertEqual(response.status_code, 202)
        rid = response.json()['run_id']
        import time
        for _ in range(100):
            state = self.client.get('/api/runs/' + rid).json()
            if state['pending'] == 0:
                break
            time.sleep(.01)
        self.assertEqual(state['correct'], 1)
        self.assertEqual(self.client.get('/api/runs/' + rid + '/report').status_code, 200)

    def test_report_renders_without_shared_output_file(self):
        from modelbench.models import RunConfig, Sample
        service = self.client.app.state.service
        rid = service.create(RunConfig(), [Sample('a', 'Echo: OK', 'OK')])
        service.run(rid)
        with patch.object(Path, 'write_text', side_effect=AssertionError('shared report file')):
            response = self.client.get('/api/runs/' + rid + '/report')
        self.assertEqual(response.status_code, 200)
        self.assertIn('</html>', response.text)
        self.assertIn(rid, response.text)

    def test_unknown_fields_and_dataset_paths_rejected(self):
        for body in [{'dataset': '/etc/passwd'}, {'samples': [], 'extra': True}]:
            self.assertEqual(self.client.post('/api/runs', json=body).status_code, 422)

    def test_remote_endpoint_rejected(self):
        body = {'samples': [{'id': 'a', 'prompt': 'test', 'expected': 'x'}],
                'config': {'backend': 'openai', 'model': 'x', 'base_url': 'https://example.com/v1'}}
        self.assertEqual(self.client.post('/api/runs', json=body).status_code, 422)

    def test_cross_origin_and_foreign_host_rejected(self):
        self.assertEqual(self.client.post('/api/runs', headers={'Origin': 'https://evil.example'}, json={}).status_code, 403)
        self.assertEqual(self.client.get('/healthz', headers={'Host': 'evil.example'}).status_code, 403)

    def test_body_limit(self):
        response = self.client.post('/api/runs', content=b' ' * (1024 * 1024 + 1), headers={'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 413)

    def test_unknown_run(self):
        self.assertEqual(self.client.get('/api/runs/' + 'a' * 32).status_code, 404)

    def test_transformers_loading_is_cli_only(self):
        for model in ['../outside', './model', '../..', 'Qwen/Qwen2.5-0.5B-Instruct']:
            body = {'samples': [{'id': 'a', 'prompt': 'x', 'expected': 'y'}],
                    'config': {'backend': 'transformers', 'model': model}}
            self.assertEqual(self.client.post('/api/runs', json=body).status_code, 422)

    def test_strict_json_and_huge_number(self):
        for raw in [
            '{"samples":[{"id":"x","prompt":"x","expected":"a","expected":"b"}]}',
            '{"samples":[{"id":"x","prompt":"x","expected":"a"}],"config":{"timeout_s":' + '1' + '0'*400 + '}}',
            '[' * 1100 + '0' + ']' * 1100,
        ]:
            self.assertEqual(self.client.post('/api/runs', content=raw, headers={'Content-Type':'application/json'}).status_code, 422)


def test_cancelled_admission_does_not_leak_slots(tmp_path):
    import httpx
    app = create_app(tmp_path / 'cancel.db')
    entered, release = threading.Event(), threading.Event()
    original = app.state.service.create
    def slow_create(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    async def scenario():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                with patch.object(app.state.service, 'create', side_effect=slow_create):
                    task = asyncio.create_task(client.post('/api/runs', json={'samples': [
                        {'id':'a','prompt':'Echo: A','expected':'A'}]}))
                    assert await asyncio.to_thread(entered.wait, 2)
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    release.set()
                    for _ in range(200):
                        runs = app.state.service.store.list_runs()
                        if runs and runs[0]['status'] == 'completed':
                            break
                        await asyncio.sleep(.01)
                    assert runs[0]['status'] == 'completed'
                    # Terminal status is committed before the worker's finally
                    # block. Drain it before asserting admission-slot cleanup.
                    await asyncio.wrap_future(app.state.pool.submit(lambda: None))
                    assert all(app.state.slots.acquire(blocking=False) for _ in range(8))
                    for _ in range(8):
                        app.state.slots.release()
    asyncio.run(scenario())
