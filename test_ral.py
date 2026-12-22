import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src/iv_pkg"))
from iv_pkg.paper_control import (observation, smooth, teacher, steer,
                                  command_speed, reward, progress_delta)


class TestRAL(unittest.TestCase):
    def test_wrap(self):
        np.testing.assert_allclose(observation(7, -np.arange(15), 13), [7,13,3,10,-10])

    def test_limits(self):
        np.testing.assert_allclose(smooth([8,-1],[1,.7]), [1.6,.65])

    def test_no_ceiling(self):
        np.testing.assert_allclose(smooth([4,1.15],[3,.7]), [3.2,.79])

    def test_no_floor(self):
        np.testing.assert_allclose(smooth([.35,.45],[1,.7]), [.87,.65])

    def test_invalid(self):
        for action in ([1], [1,np.nan], [1,2,3]):
            with self.assertRaises(ValueError):
                smooth(action,[1,.7])

    def test_steering(self):
        points = np.array([[0.,0.],[5.,0.]])
        for y, wanted in [(-.1,.1),(1,-.35),(-1,.35)]:
            a,t = steer(points,0,np.array([0,y]),0,[1,.5])
            self.assertAlmostEqual(a,wanted)
            np.testing.assert_allclose(t,[1,0])

    def test_teacher(self):
        np.testing.assert_allclose(teacher(3), [1,.9])
        np.testing.assert_allclose(teacher(18), [2.5,.65])

    def test_speeds(self):
        for name,expected in [('montreal',11.6),('yasmarina',11.72),('hardware',6)]:
            self.assertAlmostEqual(command_speed(10,name,6),expected)
        with self.assertRaises(ValueError):
            command_speed(10,'hardware',7)

    def test_reward(self):
        self.assertAlmostEqual(reward(5,1,.5,.2,.1,True,2),
                               9-3*.55-.4*.5-1.5*.2-2*.1+1.5-10+2)
        self.assertEqual(reward(100,1,.5,.2,.1,False,2),100)
        self.assertEqual(reward(0,1,.5,.2,.1,True,-100),-30)

    def test_progress(self):
        self.assertEqual(progress_delta(None,93,100),0)
        self.assertEqual(progress_delta(99,1,100),2)
        self.assertEqual(progress_delta(2,1,100),-1)


if __name__ == "__main__":
    unittest.main()
