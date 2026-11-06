import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modelbench.models import Generation, RunConfig, Sample
from modelbench.service import Service, RunBusy


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = Service(Path(self.tmp.name) / 'runs.db')
        self.samples = [Sample('a', 'Echo: A', 'A'), Sample('b', 'Echo: B', 'B')]

    def tearDown(self):
        self.tmp.cleanup()

    def test_end_to_end_and_resume_does_not_repeat(self):
        rid = self.svc.create(RunConfig(), self.samples)
        with patch('modelbench.service.execute', return_value=iter([
            ('a', Generation('A', .1)), ('b', Generation('wrong', .2))])) as execute:
            result = self.svc.run(rid)
        self.assertEqual(result['accuracy_all_samples'], .5)
        self.assertEqual(result['pending'], 0)
        with patch('modelbench.service.execute') as execute:
            self.svc.run(rid)
            execute.assert_not_called()

    def test_interruption_preserves_completed_results(self):
        rid = self.svc.create(RunConfig(), self.samples)
        def interrupted(*args, **kwargs):
            yield 'a', Generation('A', .1)
            raise KeyboardInterrupt()
        with patch('modelbench.service.execute', side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.svc.run(rid)
        self.assertEqual(self.svc.store.get_run(rid)['status'], 'interrupted')
        with patch('modelbench.service.execute', return_value=iter([('b', Generation('B', .2))])) as execute:
            self.svc.run(rid)
            self.assertEqual([s.id for s in execute.call_args.args[1]], ['b'])

    def test_generator_failure_is_visible(self):
        rid = self.svc.create(RunConfig(), self.samples)
        with patch('modelbench.service.execute', side_effect=RuntimeError('private response')):
            summary = self.svc.run(rid)
        self.assertEqual(summary['status'], 'failed')
        self.assertEqual(summary['errors'], 2)
        self.assertNotIn('private response', str(self.svc.store.results(rid)))

    def test_unknown_run_id_cannot_traverse(self):
        with self.assertRaises((ValueError, KeyError)):
            self.svc.run('../outside')

    def test_run_lock_excludes_another_coordinator(self):
        rid = self.svc.create(RunConfig(), self.samples)
        with self.svc.lock(rid):
            with self.assertRaises(RunBusy):
                self.svc.run(rid)

    def test_resume_repairs_status_after_final_result_commit(self):
        rid = self.svc.create(RunConfig(), self.samples)
        self.svc.run(rid)
        self.svc.store.set_status(rid, 'running')
        with patch('modelbench.service.execute') as execute:
            self.assertEqual(self.svc.run(rid)['status'], 'completed')
            execute.assert_not_called()

    def test_snapshot_uses_one_result_read(self):
        rid = self.svc.create(RunConfig(), self.samples)
        with patch.object(self.svc.store, 'results', wraps=self.svc.store.results) as results:
            summary, rows = self.svc.snapshot(rid)
            self.assertEqual(summary['completed'], len(rows))
            self.assertEqual(results.call_count, 1)


if __name__ == '__main__':
    unittest.main()
