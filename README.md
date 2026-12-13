# Apex — autonomous racing simulator

A native Qt desktop application for testing a learned racing controller against recorded Formula 1 qualifying laps. Run a new simulation, change the car setup, compare braking zones and inspect the velocity trace at any point on the circuit.

![Apex desktop, comparing Monza against Max Verstappen](docs/studio.jpg)

## AX-01 · 3D garage

![Blender render of the AX-01](docs/ax01.jpg)

Choose **3D garage** in the circuit view menu. Drag to orbit, scroll to zoom and double-click to reset. Scrub the lap to inspect the front steering angle, wheel motion and drag-reduction flap. Select **Chase camera** to follow the car along the simulated path.

The [editable Blender model](assets/AX01.blend) uses metres, with +X forward and +Y left. Its 3.55 m wheelbase matches the simulation, with axle centers at +1.93 m and −1.62 m relative to the mass center. Straight-ahead width is 2.00 m and tire diameter is 0.72 m. These are model dimensions. The bodywork is an original design, with orange and cyan finishes to distinguish the two traces. The recorded driver is represented by the same geometry. It is not a reconstruction of a specific constructor's vehicle.

The native renderer uses the indexed mesh in **assets/ax01.npz**. A C++ depth buffer resolves overlapping surfaces. Wheel spin integrates speed under a rolling assumption, steering follows the steering state, and the flap rotates from the DRS flag. The reference car has no recorded steering angle and its spin is estimated from distance. The garage is a visual inspection tool. Adjusting the 3D surface does not recalculate the aerodynamic model.

To rebuild the model and regenerate the packed mesh, use Blender 4.3.2 and run the following from the repository root. This overwrites the generated Blender file, so save manual edits separately.

```sh
blender --background --python-exit-code 1 --python assets/build.py
```

## Run on macOS or Linux

Install Python 3.12 with pip, Make and a C++20 compiler. On macOS the compiler and Make ship with Xcode Command Line Tools. The first launch installs the runtime dependencies into a project-local virtual environment and compiles the physics engine.

```sh
git clone https://github.com/KennyMx/Apex.git
cd Apex
./Launch.command
```

The included ONNX weights and circuit data let the app run offline after setup. The launcher prefers Python 3.12. Tested on Linux x86-64. The macOS launcher is included, but the build has not been verified on Apple Silicon.

### Try a comparison

1. Choose Monza, PPO · best, and Max Verstappen. The app computes a flying lap on startup. Choose **Run simulation** after editing a setup.
2. Choose **Same time** and press Space to watch both cars. **Same distance** compares each driver at the same fraction of their own lap. Orange is Apex. Cyan is the recorded reference.
3. Choose **Next braking zone**. Corner detail removes the overview's visual line separation. Select **Chase camera** to see the road from behind the simulated car. Click the speed trace to seek.
4. Set command delay to 40 ms and run again. Inspect the departure. **Run history** restores completed or failed runs from local SQLite. **Export CSV** includes the simulation, reference telemetry and signed time gap.
5. Switch to **Planner only** to isolate what the learned controller changes. **PPO · early** uses the 8,192-step checkpoint. **PPO · INT8** runs quantized weights.

## Measured results

One deterministic rolling start per circuit with the same car setup. Seconds are interpolated at the finish line. These are in-simulator results on training circuits. Human laps provide context and validation targets.

| Circuit | Planner | Planner + PPO | Verstappen | Mean absolute speed error vs VER |
|---|---:|---:|---:|---:|
| Monza | 82.335 | 81.914 | 79.662 | 11.0 km/h |
| Spielberg | 65.862 | 65.421 | 64.314 | 14.8 km/h |
| Silverstone | 85.762 | 85.176 | 86.203 | 17.1 km/h |
| Suzuka | 87.498 | 86.924 | 88.197 | 17.9 km/h |

The selected checkpoint improved on the planner by 0.42–0.59 s. In this experiment the controller finished every circuit with 30 ms of extra command delay and departed on every circuit at 40 ms. Delay applies to the entire command, including steering. Inference timing measures only the actor call. See [the full sweep](results/benchmark.json), [training history](results/training.json) and [precision comparison](results/precision.json).

### How the simulator works

- **Geometry** — Four independently sourced centerlines with asymmetric widths are resampled at roughly 2.5 m spacing. A periodic constrained quadratic program chooses lateral offsets to reduce curvature and preserve clearance. A backward pass plans braking from the available grip.
- **Dynamics** — The C++ dynamic bicycle model integrates planar motion at 200 Hz. Front and rear axle slip determine lateral forces. A friction circle limits the remaining force available for braking and drive. The engine models load sensitivity, longitudinal load transfer, downforce, drag, estimated grade, steering slew rate, power limits and eight gears with shift interruptions.
- **Control** — Every 50 ms, the policy sees 19 simulated range beams, vehicle state, heading, offset, speed error and curvature preview. PPO adjusts the lateral aim point and target speed. A yaw-feedback controller converts that target to steering, throttle and braking. The actor has access to a track map. It does not generate raw actuator commands from vision.
- **Learning** — One shared PyTorch actor trains from random starts on all four circuits. Progress, throttle use, path deviation, steering changes, departures and finishes shape the reward. Training lasted 131,072 steps. The lowest aggregate time among complete evaluations occurred at 122,880 steps. The final checkpoint missed Monza.
- **Runtime** — Python loads the compiled dynamics through ctypes. ONNX Runtime uses its Python binding by default. Build the optional C++ bridge to reuse input and output tensors. The Qt worker runs the simulation independently of playback.

### Fidelity and provenance

This is an estimated car model. The effective grip and aero settings were chosen from a grid against Verstappen's speed traces. They cannot identify private team data. The model omits suspension, individual tire temperatures, detailed power-unit deployment, track evolution, banking and weather. Car width uses a 1 m clearance on each side of the center point. The timing comparison does not prove real-world performance.

[OpenF1](https://openf1.org/docs/) supplied car data, location and timing for the shortest complete recorded qualifying lap in each selected feed for Verstappen, Norris and Leclerc. 2024 session IDs are 9586, 9541, 9554 and 9492 respectively in table order. The importer fits rotation, translation, uniform scale and start-line phase. Altitude and DRS availability are estimated from the three references. Position feeds can follow a common path. Map-fit RMS includes line choice and registration error. Meter-scale positioning and exact driver lines cannot be inferred reliably. Human brake is binary, while simulated brake is a continuous command. Sector estimates use each reference lap's normalized distance at its split times.

Track data from [TUMFTM](https://github.com/TUMFTM/racetrack-database), © OpenStreetMap contributors. See [data attribution and licensing](data/tracks/README.md). The chase view projects sampled elevation and road edges. It does not reproduce trackside scenery.

## Development

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make
make test
python apex.py
python evaluate.py
python calibrate.py
```

For training, quantization or refreshing the telemetry, install the extra dependencies. Training and ingestion overwrite their respective generated outputs. Restart the application after replacing them.

```sh
python -m pip install -r training.txt
python ingest.py       # optional network refresh
python train.py        # 16 rounds of 8,192 steps
python quantize.py
python evaluate.py
```

For the optional native path, point ORT to an extracted ONNX Runtime 1.22.0 C++ SDK containing include and lib directories. The SIMD build requires a compiler supporting OpenMP SIMD.

```sh
make simd
make ort.so ORT=/absolute/path/to/onnxruntime-sdk
make test
python evaluate.py --native
python quantize.py --native
```

The model comparison uses three Monza laps per precision and excludes the first 20 inference calls from latency statistics. Hardware and compiler differences affect the numbers. SQLite history lives in the operating system's application data directory. Python and C++ parity is tested when the optional bridge is present.
