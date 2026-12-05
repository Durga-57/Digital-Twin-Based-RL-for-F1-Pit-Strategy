"""Data-contract checks for the workstation, without training or network calls."""
import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = json.loads((HERE.parent / 'public/data/workstation.json').read_text(encoding='utf8'))
REPORT = BUNDLE['report']
EXPLANATIONS = BUNDLE['explanations']
CONTEXT = BUNDLE['context']


class WorkstationArtifacts(unittest.TestCase):
    def test_matching_model_and_run(self):
        self.assertEqual(REPORT['runId'], CONTEXT['runId'])
        self.assertEqual(REPORT['runId'], EXPLANATIONS['runId'])
        self.assertTrue(any(t['shaping'] and t['seed'] == EXPLANATIONS['trainingSeed']
                            and t['sha256'] == EXPLANATIONS['checkpointSha256'] for t in REPORT['training']))
        historical = BUNDLE['historical']
        provenance = historical['provenance']
        case = next(r for r in REPORT['decisions'] if r['circuit'] == historical['race']['circuit'])
        self.assertEqual(REPORT['runId'], provenance['runId'])
        self.assertEqual(EXPLANATIONS['checkpointSha256'], provenance['checkpointSha256'])
        self.assertEqual(case['seed'], provenance['scenarioSeed'])
        self.assertEqual(case['laps'], historical['predicted'])
        self.assertEqual(CONTEXT['circuits'][case['circuit']]['frames'], historical['actual'])

    def test_explanation_joins_preserve_actions_and_q_values(self):
        for run in REPORT['decisions']:
            for lap in run['laps']:
                with self.subTest(circuit=run['circuit'], lap=lap['lap']):
                    matches = [d for d in EXPLANATIONS['decisions'] if d['circuit'] == run['circuit'] and d['lap'] == lap['lap']]
                    self.assertEqual(len(matches), 1)
                    self.assertEqual(matches[0]['action'], lap['action'])
                    self.assertEqual(matches[0]['qValues'], lap['qValues'])
                    self.assertTrue(matches[0]['legalActions'][lap['action']])
                    self.assertEqual(sum(a['action'] == lap['action'] for a in matches[0]['alternatives']), 1)

    def test_scatter_reconstructs_reported_validation(self):
        for validation in REPORT['calibration']['validation']:
            circuit = validation['raceId'].split('-', 1)[1]
            errors = [r['predicted'] - r['observed'] for r in CONTEXT['circuits'][circuit]['residuals']]
            with self.subTest(circuit=circuit):
                self.assertEqual(len(errors), validation['n'])
                self.assertAlmostEqual(sum(abs(e) for e in errors) / len(errors), validation['mae'], places=9)
                self.assertAlmostEqual(sum(errors) / len(errors), validation['bias'], places=9)
                self.assertAlmostEqual(math.sqrt(sum(e * e for e in errors) / len(errors)), validation['rmse'], places=9)

    def test_historical_laps_are_unique_and_cover_replay(self):
        for run in REPORT['decisions']:
            frames = CONTEXT['circuits'][run['circuit']]['frames']
            self.assertEqual(len(frames), len({f['lap'] for f in frames}))
            self.assertTrue({l['lap'] for l in run['laps']}.issubset({f['lap'] for f in frames}))
            for frame in frames:
                self.assertEqual(len(frame['drivers']), len({d['driver'] for d in frame['drivers']}))
                for driver in frame['drivers']:
                    self.assertEqual(len(driver['sectors']), 3)
                    self.assertTrue(driver['gap'] is None or driver['gap'] >= 0)


if __name__ == '__main__':
    unittest.main()
