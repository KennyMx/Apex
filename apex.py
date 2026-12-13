"""Apex desktop simulator. Every Run computes a fresh closed-loop trajectory."""

import sys, time, sqlite3, json, io
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QStandardPaths
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QHBoxLayout,
    QVBoxLayout,
    QSlider,
    QDoubleSpinBox,
    QMessageBox,
    QFileDialog,
    QDialog,
    QListWidget,
    QFrame,
)
from analysis_lap import braking_points, paired, brake_note
from panels import Map, Graph, AI, REF
from circuits import ROOT, SESSIONS, Circuit
from evaluate import policy, simulate, compare, baseline, COLUMNS
from race import DEFAULT

STYLE = """
QWidget{background:#0c1118;color:#e6edf6;font-size:13px;font-family:Arial}
QFrame#box{background:#141b24;border:1px solid #253140;border-radius:12px}
QLabel{background:transparent}
QComboBox,QDoubleSpinBox,QPushButton{background:#1d2733;border:1px solid #2c394a;border-radius:6px;padding:7px 9px}
QPushButton:hover,QComboBox:hover{background:#304056}
QPushButton:disabled{color:#8090a2}
QPushButton#run{background:#ff744b;color:#121620;font-weight:bold}
QSlider::groove:horizontal{height:4px;background:#344458}
QSlider::sub-page:horizontal{background:#ff744b}
QSlider::handle:horizontal{width:13px;margin:-5px 0;border-radius:6px;background:#fafafa}
QListWidget{font-family:monospace;padding:12px}
QListWidget::item{padding:10px}
"""
DRIVERS = {"VER": "Max Verstappen", "NOR": "Lando Norris", "LEC": "Charles Leclerc"}
MODELS = {
    "PPO · best": "apex",
    "PPO · early": "step1",
    "PPO · INT8": "int8",
    "Planner only": None,
}


def label(s="", size=13, color="#e6edf6", bold=False):
    l = QLabel(s)
    l.setStyleSheet(
        f"font-size:{size}px;color:{color};font-weight:{700 if bold else 400}"
    )
    return l


def combo(items):
    q = QComboBox()
    q.addItems(list(items))
    return q


def button(text, fn):
    q = QPushButton(text)
    q.clicked.connect(fn)
    return q


def group(layout, *items):
    for item in items:
        if isinstance(item, int):
            layout.addStretch(item)
        elif isinstance(item, QWidget):
            layout.addWidget(item)
        else:
            layout.addLayout(item)
    return layout


def box():
    w = QFrame()
    w.setObjectName("box")
    l = QVBoxLayout(w)
    l.setContentsMargins(15, 13, 15, 13)
    return w, l


def lap_time(t):
    return f"{int(t//60)}:{t%60:06.3f}"


class Worker(QThread):
    result = Signal(object)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def run(self):
        try:
            name, model, setup, delay_ms = self.cfg
            stem = MODELS[model]
            fn = (
                policy(ROOT / f"models/{stem}.onnx", (ROOT / "ort.so").exists())
                if stem
                else baseline
            )
            self.result.emit(simulate(name, fn, setup, delay_ms))
        except Exception as error:
            self.result.emit(str(error))


class Window(QMainWindow):
    def __init__(self, db=None):
        super().__init__()
        self.setWindowTitle("Apex   /   Simulation studio")
        self.resize(1280, 865)
        self.setStyleSheet(STYLE)
        self.worker = None
        self.a = None
        self.t = 0.0
        if db is None:
            folder = Path(
                QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
            )
            folder.mkdir(parents=True, exist_ok=True)
            db = folder / "runs.sqlite"
        self.db = sqlite3.connect(db)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY,created DEFAULT CURRENT_TIMESTAMP,config TEXT,finished INTEGER,trace BLOB)"
        )
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 15, 20, 14)
        root.setSpacing(12)
        self.track = combo(SESSIONS)
        self.model = combo(MODELS)
        self.driver = combo(DRIVERS.values())
        self.driver.currentIndexChanged.connect(self.reference)
        self.runbtn = button("Run simulation", self.run)
        self.runbtn.setObjectName("run")
        self.history = button("Run history", self.show_history)
        self.export = button("Export CSV", self.save)
        root.addLayout(
            group(
                QHBoxLayout(),
                label("◢  APEX", 24, AI, True),
                label("   SIMULATION STUDIO", 12, "#9faec0", True),
                1,
                self.history,
                self.export,
                button("About", self.about),
            )
        )
        toolbar = QHBoxLayout()
        self.inputs = []
        for title, widget in [("Circuit", self.track), ("Control", self.model)]:
            group(toolbar, group(QVBoxLayout(), label(title, 11, "#a6b6c9"), widget))
        for title, value, low, high, step in zip(
            [
                "Mass · kg",
                "Tire grip",
                "Power · kW",
                "Downforce · m²",
                "Drag · m²",
                "Delay · ms",
            ],
            [DEFAULT[0], DEFAULT[1], DEFAULT[2] / 1000, DEFAULT[3], DEFAULT[4], 0],
            [780, 1.4, 500, 3, 1, 0],
            [980, 2.4, 850, 7, 2, 400],
            [5, 0.02, 5, 0.1, 0.02, 5],
        ):
            spin = QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(0 if step >= 1 else 2)
            spin.setSingleStep(step)
            spin.setValue(value)
            self.inputs.append(spin)
            group(toolbar, group(QVBoxLayout(), label(title, 11, "#a6b6c9"), spin))
        self.inputs[-1].setReadOnly(False)
        group(toolbar, group(QVBoxLayout(), label(" "), self.runbtn))
        root.addLayout(toolbar)
        self.status = label("Preparing simulation", 12, "#acbed3")
        root.addWidget(self.status)
        split = QHBoxLayout()
        root.addLayout(split, 5)
        frame, layout = box()
        split.addWidget(frame, 7)
        self.map = Map()
        self.map.setMinimumSize(440, 230)
        self.view = combo(["Circuit", "Corner detail", "Chase camera", "3D garage"])
        self.view.currentIndexChanged.connect(self.zoom)
        self.sync = combo(["Same distance", "Same time"])
        self.sync.currentIndexChanged.connect(self.refresh)
        group(
            layout,
            group(
                QHBoxLayout(),
                label("Racing lines", 16, "white", True),
                1,
                self.view,
                self.sync,
                button("Next braking zone", self.braking),
            ),
            self.map,
        )
        frame, layout = box()
        split.addWidget(frame, 4)
        self.time_ai = label("", 22, AI, True)
        self.time_ref = label("", 22, REF, True)
        self.delta = label("", 16, "#ffffff", True)
        self.story = label("", 13, "#cbd7e6")
        self.story.setWordWrap(True)
        self.story.setMinimumHeight(42)
        self.sector = QLabel()
        self.sector.setTextFormat(Qt.RichText)
        self.note = label("", 11, "#a1b1c5")
        self.note.setWordWrap(True)
        group(
            layout,
            group(
                QHBoxLayout(), label("2024  /  Q", 12, "#aabacf", True), 1, self.driver
            ),
            group(QHBoxLayout(), label("APEX", 13, AI, True), 1, self.time_ai),
            group(QHBoxLayout(), label("REFERENCE", 13, REF, True), 1, self.time_ref),
            self.delta,
            self.story,
            self.sector,
            1,
            self.note,
        )
        frame, layout = box()
        root.addWidget(frame, 3)
        self.mode = combo(["Speed · km/h", "Throttle · %", "Brake · %", "Gear", "DRS"])
        self.mode.currentIndexChanged.connect(self.refresh)
        self.graph = Graph()
        self.graph.setMinimumHeight(107)
        self.value = label("", 14, AI, True)
        self.refval = label("", 14, REF, True)
        self.forces = label("", 12, "#bdc9d8")
        group(
            layout,
            group(QHBoxLayout(), self.mode, self.value, self.refval, 1, self.forces),
            self.graph,
        )
        self.play = button("Play", self.toggle)
        self.play.setShortcut("Space")
        self.rate = combo(["0.25×", "0.5×", "1×", "2×", "4×"])
        self.rate.setCurrentIndex(2)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 10000)
        self.slider.sliderMoved.connect(self.scrub)
        self.slider.valueChanged.connect(self.scrub)
        self.pos = label("", 13)
        self.pos.setMinimumWidth(175)
        root.addLayout(
            group(
                QHBoxLayout(),
                button("Restart", lambda: self.seek(0)),
                self.play,
                self.rate,
                self.slider,
                self.pos,
            )
        )
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        for w in (self.map, self.graph):
            w.seek.connect(self.seek)
        self.run()

    def run(self):
        if self.worker and self.worker.isRunning():
            return
        self.pause()
        values = [x.value() for x in self.inputs]
        delay = round(values.pop() / 5) * 5
        self.inputs[-1].setValue(delay)
        values[2] *= 1000
        cfg = [self.track.currentText(), self.model.currentText(), values, delay]
        self.status.setText("Computing controls and integrating vehicle dynamics…")
        self.runbtn.setEnabled(False)
        self.history.setEnabled(False)
        self.worker = Worker(cfg)
        self.worker.result.connect(self.receive)
        self.worker.start()

    def receive(self, result):
        self.runbtn.setEnabled(True)
        self.history.setEnabled(True)
        if isinstance(result, str):
            self.status.setText("Simulation failed • " + result)
            return
        a, finish = result
        buf = io.BytesIO()
        np.save(buf, a)
        with self.db:
            self.db.execute(
                "INSERT INTO runs(config,finished,trace) VALUES(?,?,?)",
                (json.dumps(self.worker.cfg), int(finish), buf.getvalue()),
            )
        self.display(self.worker.cfg, a, finish)

    def display(self, cfg, a, finish):
        self.pause()
        self.cfg = cfg
        self.a = a
        self.finish = finish
        self.t = 0
        name, model, values, delay = cfg
        self.c = Circuit(name)
        result = lap_time(a[-1, 1]) if finish else f"Departure at {a[-1,0]:.0f} m"
        self.status.setText(
            f"{name}    /    {model}    /    {values[0]:g} kg    /    μ {values[1]:g}    /    {values[2]/1000:g} kW    /    Lift area {values[3]:g}    /    Drag area {values[4]:g}    /    Delay {delay} ms     •     {result}"
        )
        self.reference()

    def reference(self):
        if self.a is None:
            return
        self.key = list(DRIVERS)[self.driver.currentIndex()]
        self.r = self.c.refs[self.key]
        for w in (self.map, self.graph):
            w.set_run(self.c, self.a, self.key)
        self.zones = braking_points(self.a[:, 0], self.a[:, 6])
        self.ref_zones = braking_points(self.map.dist, self.r[:, 6] * 100)
        self.time_ai.setText(lap_time(self.a[-1, 1]) if self.finish else "DNF")
        self.time_ref.setText(lap_time(self.r[-1, 0]))
        stats = compare(self.c, self.a, self.key)
        rows = (
            "<tr><td>SECTOR</td><td>APEX</td><td>" + self.key + "</td><td>GAP</td></tr>"
        )
        for j, (a, b) in enumerate(zip(stats["sectors"], self.c.sectors[self.key])):
            rows += (
                f"<tr><td>S{j+1}</td><td>{a:.3f}</td><td>{b:.3f}</td><td>{a-b:+.3f}</td></tr>"
                if a
                else f"<tr><td>S{j+1}</td><td>—</td><td>{b:.3f}</td><td>—</td></tr>"
            )
        self.sector.setText('<table width="100%" cellspacing="6">' + rows + "</table>")
        self.note.setText(
            f"Mean speed error {stats['speed_mae']:.1f} km/h   •   Map fit RMS {self.c.errors[self.key]:.1f} m\nEstimated positions and modeled car dynamics."
        )
        self.refresh()

    def refresh(self):
        if self.a is None:
            return
        clock = self.sync.currentIndex() == 1
        self.graph.mode = self.mode.currentIndex()
        for w in (self.map, self.graph):
            w.frame(self.t, clock)
        s = self.map.s
        rtime = np.interp(s, self.map.dist, self.r[:, 0])
        gap = self.t - rtime
        self.delta.setText(
            (
                "Level"
                if abs(gap) < 0.001
                else f"{abs(gap):.3f} s " + ("ahead" if gap < 0 else "behind")
            )
            + f" at {s:,.0f} m"
        )
        row = self.a[np.searchsorted(self.a[:, 1], self.t).clip(0, len(self.a) - 1)]
        speed = row[4] - np.interp(s, self.map.dist, self.r[:, 4])
        message = brake_note(s, self.zones, self.ref_zones, self.key)
        pace = (
            f"At this distance Apex is {abs(speed):.0f} km/h "
            + ("slower" if speed < 0 else "faster")
            + f" than {self.key}."
            if abs(speed) > 0.5
            else "Speeds match to within 1 km/h."
        )
        self.story.setText(pace + " " + message)
        j = self.graph.mode + 4
        self.value.setText(f"APEX   {row[j]:.0f}")
        self.refval.setText(
            f"{self.key}   {np.interp(self.map.ref_s,self.map.dist,self.r[:,j])*(100 if j==6 else 1):.0f}"
        )
        self.forces.setText(
            f"Longitudinal {row[9]:+.2f} g     Lateral {row[10]:+.2f} g     Steering {row[11]:+.1f}°"
        )
        self.pos.setText(f"{lap_time(self.t)}    /    {s:,.0f} m")
        self.slider.blockSignals(True)
        self.slider.setValue(round(10000 * self.t / self.a[-1, 1]))
        self.slider.blockSignals(False)

    def zoom(self, index):
        self.map.detail = index == 1
        self.map.chase = index == 2
        self.map.garage = index == 3
        self.map.setCursor(Qt.OpenHandCursor if index == 3 else Qt.CrossCursor)
        self.map.update()

    def braking(self):
        if self.a is None:
            return
        if len(self.zones):
            ds = self.zones
            future = ds[ds > self.map.s + 70]
            self.seek(future[0] if len(future) else ds[0])
            self.view.setCurrentIndex(1)

    def toggle(self):
        if self.a is None:
            return
        if self.timer.isActive():
            self.pause()
            return
        if self.t >= self.a[-1, 1]:
            self.t = 0
        self.last = time.monotonic()
        self.timer.start()
        self.play.setText("Pause")

    def pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def tick(self):
        now = time.monotonic()
        self.t = min(
            self.a[-1, 1],
            self.t + (now - self.last) * float(self.rate.currentText()[:-1]),
        )
        self.last = now
        if self.t >= self.a[-1, 1]:
            self.pause()
        self.refresh()

    def seek(self, s):
        if self.a is None:
            return
        self.pause()
        self.t = np.interp(s, self.a[:, 0], self.a[:, 1])
        self.refresh()

    def scrub(self, n):
        if self.a is None:
            return
        self.pause()
        self.t = self.a[-1, 1] * n / 10000
        self.refresh()

    def show_history(self):
        self.pause()
        dlg = QDialog(self)
        dlg.setWindowTitle("Run history")
        dlg.resize(760, 440)
        items = QListWidget()
        ids = []
        for i, created, config, finish in self.db.execute(
            "SELECT id,created,config,finished FROM runs ORDER BY id DESC"
        ):
            name, model, vals, delay = json.loads(config)
            ids.append(i)
            items.addItem(
                f"#{i}   {created} UTC   {name}   {model}   μ {vals[1]:g}   {delay} ms   "
                + ("Finished" if finish else "DNF")
            )
        items.setCurrentRow(0)
        group(QVBoxLayout(dlg), items, button("Load selected run", dlg.accept))
        if dlg.exec() and ids:
            config, finish, trace = self.db.execute(
                "SELECT config,finished,trace FROM runs WHERE id=?",
                (ids[items.currentRow()],),
            ).fetchone()
            cfg = json.loads(config)
            self.track.setCurrentText(cfg[0])
            self.model.setCurrentText(cfg[1])
            vals = cfg[2].copy()
            vals[2] /= 1000
            for box_, val in zip(self.inputs, vals + [cfg[3]]):
                box_.setValue(val)
            self.display(cfg, np.load(io.BytesIO(trace), allow_pickle=False), finish)

    def save(self):
        if self.a is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export simulation", self.c.name + ".csv", "CSV (*.csv)"
        )
        if path:
            np.savetxt(
                path,
                paired(self.c, self.a, self.key),
                delimiter=",",
                header=COLUMNS
                + f",{self.key}_time_s,ref_kmh,ref_throttle_pct,ref_brake_flag,ref_gear,ref_drs,gap_s,speed_difference_kmh",
                comments="",
            )

    def about(self):
        QMessageBox.information(
            self,
            "Apex",
            "Run computes a new trajectory using C++ dynamics. The orange AI adjusts a planned path and speed. Cyan represents a recorded 2024 qualifying lap from OpenF1. Compare by distance for corner analysis or by time for a ghost race.\n\nOverview paths are offset. Corner detail uses approximate registered locations. Human braking is on/off. Simulated brake is a command percentage. Track widths come from TUMFTM and OpenStreetMap contributors. Positions cannot establish the exact line. Car parameters are estimates. Delay rounds to a 5 ms physics step.",
        )

    def closeEvent(self, event):
        if self.worker:
            self.worker.wait()
        self.db.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Apex")
    win = Window()
    win.show()
    sys.exit(app.exec())
