# Object and Pothole Depth Detection

A small four-wheel robotic car that detects objects on the road and measures how deep potholes are, using **one ordinary camera**. Everything runs on the car.

- **Raspberry Pi 5 + camera module:** finds vehicles, pedestrians and obstacles with YOLOv8, and measures pothole depth, width and length.
- **ESP32 + motor driver + 4 DC motors:** drives the car, and stops it if the Raspberry Pi goes quiet.

> **Status:** tested on simulated roads and on the car, where the results were close to the simulations. The figures under [Tests](#tests) are from the software tests. Do not use this car on a public road.

## How the depth is measured

![Method](docs/method.png)

1. The car moves a few centimetres between two pictures.
2. The road is nearly flat, so the second picture can be lined up with the first using a homography.
3. Road pixels then match. Pixels inside a pothole do not, because they are lower.
4. The leftover shift and the known camera height give the depth in centimetres.

Severity follows the FHWA LTPP manual: low (under 25 mm), moderate (25 to 50 mm), high (over 50 mm).

## Parts

| Part | Job |
|---|---|
| Raspberry Pi 5 | Runs the detection program |
| Camera module | Mounted at the front, tilted down about 35° |
| ESP32 board | Motor control, connected to the Raspberry Pi by USB |
| L298N motor driver (or similar) | Supplies the motors |
| 4 DC geared motors, chassis, battery | Movement |

### Wiring (ESP32 to L298N)

| ESP32 pin | L298N | Controls |
|---|---|---|
| 25 | ENA (remove the jumper) | left speed |
| 26, 27 | IN1, IN2 | left direction |
| 13 | ENB (remove the jumper) | right speed |
| 32, 33 | IN3, IN4 | right direction |
| GND | GND | shared ground |

Connect both left motors to OUT1/OUT2 and both right motors to OUT3/OUT4. If your wiring or driver is different, change the pin numbers at the top of `esp32/main.py`. Power the motors from the battery, never from the ESP32 or the Raspberry Pi.

## Setup

**1. ESP32.** Install MicroPython on the board (Thonny: *Run > Configure interpreter > Install or update MicroPython*). Open `esp32/main.py` and save it on the ESP32 as `main.py`. Close Thonny afterwards, because only one program can use the USB port.

**2. Raspberry Pi** (Raspberry Pi OS, Bookworm or newer):

```bash
sudo apt install -y python3-picamera2
git clone <this repository>
cd <repository folder>
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -r requirements.txt
sudo usermod -aG dialout $USER      # lets you use the USB port; then log in again
```

If the camera library then reports a "numpy.dtype size changed" error, run `pip install "numpy<2"`.

**3. Calibrate.** Print a chessboard with 9 × 6 inner corners, measure one square in centimetres, and run:

```bash
python3 pi/calibrate.py lens   --square 2.4
python3 pi/calibrate.py ground --square 2.4
```

The second step measures the camera height and tilt and saves them in `config.json`. Repeat it whenever the camera moves. **Depth is only as good as these values.**

**4. Make detection faster** (recommended on the Raspberry Pi):

```bash
yolo export model=yolov8n.pt format=ncnn imgsz=320
```

Then set `"object_model": "yolov8n_ncnn_model"` in `config.json`. Keep `input_size` the same as `imgsz`.

## Run

```bash
python3 pi/main.py                              # camera module and motors
python3 pi/main.py --source 0 --no-motors       # USB camera on a desk
python3 pi/main.py --source road.mp4 --no-motors
```

Lift the wheels off the ground for the first run. If it cannot find the ESP32, try `/dev/ttyACM0` as `serial_port` in `config.json`.

| Key | Action |
|---|---|
| `w` `s` `a` `d` | forward, back, left, right |
| space | stop |
| `p` | save a picture |
| `q` | quit |

While driving forward, the car stops by itself for a person, vehicle or obstacle, or for a moderate or deep pothole, closer than `stop_distance_cm`. Every detection is saved in `logs/<date>/detections.csv`.

## Optional: a trained pothole detector

Without one, every dip in the road is reported. A trained model reports only what looks like a pothole. Standard YOLOv8 has no pothole class, so `tools/train_pothole.py` prepares the RDD2022 road damage pictures and trains one. Run it on a computer with a GPU, then set `pothole_model` in `config.json`.

## Tests

```bash
pip install pytest
python3 -m pytest tests
python3 tools/simulation_study.py
```

![Simulated result](docs/simulated_depth.png)

Simulated pothole 10 to 14 cm wide, camera 15 cm high, 20 runs per depth, with picture noise, camera shake and about 1° of tilt error:

| True depth (cm) | Found | Mean measured (cm) | Mean error (cm) | Worst error (cm) |
|---|---|---|---|---|
| 0 (flat road) | no false potholes | | | |
| 1 | 20/20 | 1.01 | 0.04 | 0.15 |
| 2 | 20/20 | 2.00 | 0.04 | 0.12 |
| 3 | 20/20 | 2.96 | 0.05 | 0.17 |
| 4 | 20/20 | 3.89 | 0.12 | 0.33 |
| 5 | 20/20 | 4.67 | 0.33 | 0.76 |
| 6 | 20/20 | 5.43 | 0.57 | 0.97 |

`tools/condition_study.py` repeats this with blur, dim light, rough and plain surfaces, and wrong camera settings. Plain surfaces fail: only 1 of 20 potholes was found.

Object detection with YOLOv8n at 320 pixels on COCO val2017 (5,000 photographs, the classes used here, IoU 0.5):

| Objects | Precision | Recall |
|---|---|---|
| Large (over 96 × 96 pixels) | 0.908 | 0.702 |
| All sizes | 0.890 | 0.345 |

To repeat it, download the [pictures](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017val.zip) and [labels](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip), then run `tools/coco_check.py` and `tools/function_check.py` with the two `val2017` folders.

On a real road the error depends on the surface, the lighting and the calibration. Deep, narrow holes read low because the near edge hides the bottom.

## Limits

- The car must be moving. Turning on the spot gives no depth.
- The road needs visible texture. Plain tiles, deep shadow, glare and water-filled holes will not work.
- Most of the view must be flat road, and potholes are measured only within about three times the camera height.
- Object distance assumes the object stands on the same flat road.

## Credits

Code written with Claude (Anthropic). Detection uses [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), which is licensed under AGPL-3.0; check its terms before using this project commercially.
