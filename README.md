# AI Plastic / Non-Plastic Waste Segregator

Conveyor-belt waste sorter: a phone camera streams the belt to a laptop, OpenCV finds and tracks each item, a YOLO26 classifier labels it **plastic (P)**, **non-plastic (N)** or **unsure (R)**, and an ESP32 fires one of two MG996R servo pushers when the item reaches it. Items nobody pushes go to the reject bin.

![Block diagram](docs/figures/fig_block.png)

## Hardware

- Conveyor: plywood frame, fabric belt on PVC rollers, 12 V DC gear motor through 3D-printed spur gears, PWM motor driver
- Android phone mounted overhead as the camera (IP Webcam stream over Wi-Fi)
- Laptop running the vision pipeline
- ESP32 dev board connected to the laptop over USB serial
- 3 × TCRT5000 IR sensors (camera zone, servo 1, servo 2)
- 2 × MG996R servo pushers on a 5 V rail from an XL4015 buck converter
- 3 bins: plastic, non-plastic, reject

![Conveyor](docs/figures/conveyor.jpg)

## How it works

1. **Find**: the background (belt) colour is taken from the frame border every frame. Pixels whose Lab colour differs from it by more than a threshold form the object mask. Brightness is weighted low so shadows are ignored. Skin and glare are removed, then the mask is cleaned with morphology. Contours are filtered by area and solidity.
2. **Track**: an IoU and centroid tracker gives each object a stable ID, with EMA box smoothing. Detection runs at 8 Hz.
3. **Classify**: each tracked crop (with 40 % padding) goes through `plastic_cls.pt` at 4 Hz. Six votes are averaged:
   - average plastic probability ≥ 0.60 → **P**
   - average plastic probability ≤ 0.40 → **N**
   - anything in between → **R**
4. **Divert**: the result goes to the ESP32 over USB serial as one character (`P`, `N` or `R`). The firmware keeps two FIFOs:
   - IR1 → IR2: at IR2, servo 1 pushes **P** items.
   - IR2 → IR3: at IR3, servo 2 pushes **N** items.
   - Anything else runs off the end into the reject bin.

## Classifier results

Tested on 1,271 unseen RealWaste and TrashNet images, each passed through the object finder first:

| Measure | 9-class model | 2-class model (used) |
|---|---|---|
| Plastic recognised as plastic | 73.8 % | **84.8 %** |
| Non-plastic recognised as non-plastic | 93.7 % | **94.3 %** |
| Marked unsure (reject) | 2.4 % | 2.3 % |
| Correct when a decision is made | 91.5 % | **94.4 %** |

Limitation: hard, opaque plastics such as earphone casings are often marked non-plastic. The fix is to retrain on photos taken on the actual belt. The script can capture these: press `p` or `n`.

## Repository layout

```
vision/plastic_detect.py      laptop script: find + track + classify + serial to ESP32
models/plastic_cls.pt         2-class classifier (YOLO26n-cls)        <- used
models/waste_cls.pt           9-class RealWaste classifier (older)
models/weights.pt             YOLO26s TrashNet detector (Roboflow; not used live)
firmware/waste_segregator_esp32/   ESP32 Arduino sketch
firmware/test/                host-side test with mock Arduino.h / ESP32Servo.h
docs/figures/                 block diagram, circuit, flow, layout, accuracy, photos
docs/BOM.md                   rough bill of materials
```

## Running the vision script

```bash
pip install -r requirements.txt
python vision/plastic_detect.py
```

Settings are at the top of `vision/plastic_detect.py`:

- `SRC`: phone stream from the IP Webcam app, e.g. `http://<phone-ip>:8080/video`, or `0` for the laptop webcam.
- `SERIAL_PORT`: the ESP32 port (e.g. `"COM5"` or `"/dev/ttyUSB0"`); `None` runs without hardware.
- `ROI`: limit detection to the belt area.
- `COLOUR_THRESH`: how different from the belt colour a pixel must be to count as an object.

| Key | Action |
|---|---|
| `q` | quit |
| `r` | reset counters |
| `m` | show / hide mask |
| `p` / `n` | save boxed crops as plastic / non-plastic training photos (`my_dataset/`) |
| `g` / `x` | belt start / stop (sent to the ESP32) |

## Firmware

Arduino IDE with ESP32 core 3.x and the **ESP32Servo** library. Serial runs at 115200 baud.

| Signal | GPIO |
|---|---|
| IR1 (camera zone), IR2 (servo 1), IR3 (servo 2) | 32, 33, 25 |
| Servo 1 (plastic), Servo 2 (non-plastic) | 18, 19 |
| Motor driver PWM / IN1 / IN2 | 26 / 27 / 14 |
| Status LED | 2 |

Serial protocol:

- From the laptop: `P` / `N` / `R` results, plus these commands:
  - `G` / `S`: belt start / stop
  - `+` / `-`: belt speed
  - `C`: clear the queues
- IR inputs are debounced: 20 ms stable to count an item, 150 ms clear to re-arm.
- Servo pushes are non-blocking: 120 ms delay, 350 ms hold, 0–80°.

Host test:

```bash
cd firmware/test
g++ -std=c++17 -I. test.cpp -o fwtest && ./fwtest
# expects servo1 pushes=1, servo2 pushes=2
```

![Circuit](docs/figures/circuit_diagram.png)

## Datasets

- [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste): UCI, CC BY 4.0, 4,752 images, 9 classes.
- [TrashNet](https://github.com/garythung/trashnet): 2,527 images, 6 classes.
