import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from apex import QApplication, Window


class TestDesktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_studio(self):
        w = Window(":memory:")
        try:
            w.show()
            for i in range(4):
                if i:
                    w.track.setCurrentIndex(i)
                    w.run()
                self.assertTrue(w.worker.wait(15000))
                self.app.processEvents()
                self.assertEqual(w.c.name, w.track.currentText())
                self.assertTrue(w.finish)
                w.driver.setCurrentIndex(i % 3)
                w.sync.setCurrentIndex(i % 2)
                w.braking()
                self.assertGreater(w.t, 0)
                for view in range(3):
                    w.view.setCurrentIndex(view)
                    self.assertFalse(w.grab().isNull())
                w.toggle()
                self.assertTrue(w.timer.isActive())
                w.pause()
            w.inputs[-1].setValue(300)
            w.run()
            w.worker.wait()
            self.app.processEvents()
            self.assertFalse(w.finish)
            self.assertEqual(w.time_ai.text(), "DNF")
            self.assertEqual(w.db.execute("select count(*) from runs").fetchone()[0], 5)
        finally:
            w.close()
