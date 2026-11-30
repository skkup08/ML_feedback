import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posture_analyze import classify

def sequence(*angles):
    return [{'t': i/15, 'lean': value} for i, value in enumerate(angles)]

class PostureTest(unittest.TestCase):
    def test_reports_held_error_with_timestamp(self):
        result = classify(sequence(12,42,46,51,50,44,15),1/15)
        self.assertEqual(result['grade'], 'BAD')
        self.assertEqual(result['segments'][0]['peakAngle'],51)
        self.assertEqual(result['segments'][0]['start'],1/15)

    def test_missing_pose_does_not_bridge_error(self):
        result = classify(sequence(42,46,51,None,52,48,43),1/15)
        self.assertEqual(result['grade'], 'UNCERTAIN')
        self.assertFalse(result['segments'])

    def test_clear_clip(self):
        self.assertEqual(classify(sequence(22,16,20,18,11),1/15)['grade'],'GOOD')

if __name__ == '__main__': unittest.main()
