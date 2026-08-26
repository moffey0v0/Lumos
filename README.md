# Lumos: TinyML Voice & Gesture Controlled Smart Wand

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Hardware](https://img.shields.io/badge/Hardware-Arduino%20Nano%2033%20BLE%20Sense-00979D.svg)](https://store.arduino.cc/products/arduino-nano-33-ble-sense)
[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20Lite%20Micro-FF6F00.svg)](https://www.tensorflow.org/lite/microcontrollers)
[![Wireless](https://img.shields.io/badge/Protocol-BLE%20%2B%20HTTP-blue.svg)](https://www.bluetooth.com/)

A real-time, zero-latency interactive smart wand running entirely on an **Arduino Nano 33 BLE Sense** microcontroller. Say *"Lumos"* or wave your wand to control smart lights over Bluetooth Low Energy (BLE) without requiring cloud connection.

🎬 **Demo Video**: See `demo.mp4` in the root repository for the live hardware demonstration.

---

## ⚡ System Architecture

Two on-device TinyML models execute concurrently using a Time-Division Multiplexing (TDM) scheduler on the Arduino nRF52840 (64 MHz ARM Cortex-M4F, 256 KB SRAM):

```
                        ┌──────────────────────────────┐
                        │   Lumos Wand (Arduino Nano   │
                        │      33 BLE Sense)           │
                        └──────────────┬───────────────┘
                                       │
                ┌──────────────────────┴──────────────────────┐
                ▼                                             ▼
     ┌─────────────────────┐                       ┌─────────────────────┐
     │ Keyword Spotting    │                       │ Gesture Classifier  │
     │ (KWS Model)         │                       │ (IMU Model)         │
     │ • PDM Microphone    │                       │ • LSM9DS1 Accel/Gyro│
     │ • 49x13 MFCC + CMN  │                       │ • 119 Hz Sampling   │
     │ • TFLite Int8 (~1.6K│                       │ • TFLite Int8 Quant │
     │   params)           │                       │                     │
     └──────────┬──────────┘                       └──────────┬──────────┘
                │                                             │
                └──────────────────────┬──────────────────────┘
                                       │ (Confirmed Action)
                                       ▼
                        ┌──────────────────────────────┐
                        │   BLE Notification Transmit  │
                        │   UUID: AB12CD35...          │
                        └──────────────┬───────────────┘
                                       │ (BLE Wireless)
                                       ▼
                        ┌──────────────────────────────┐
                        │   Python BLE Bridge          │
                        │   (bleak + requests)         │
                        └──────────────┬───────────────┘
                                       │ (HTTP GET)
                                       ▼
                        ┌──────────────────────────────┐
                        │   ESP8266 IoT Light Receiver │
                        │   (WS2812B NeoPixel Ring)    │
                        └──────────────────────────────┘
```

---

## 🪄 Interaction & Command Mapping

| Trigger Source | Action / Gesture | BLE Command | ESP8266 HTTP Endpoint | LED Visual Effect |
|---|---|---|---|---|
| **Voice (KWS)** | Say *"Lumos"* | `LUMOS_ON` | `/on` | Smooth Warm White fade-in (Constant On) |
| **Motion (IMU)** | *Thrust* (Stab forward) | `LUMOS_ON` | `/on` | Smooth Warm White fade-in (Constant On) |
| **Motion (IMU)** | *Circle* (Counter-clockwise) | `CIRCLE_OFF` | `/off` | Smooth fade-out to dark |
| **Voice (KWS)** | Say *"Wingardium"* | `LEVITATE` | `/levitate` | Cool Blue breathing pulse (×3 cycles) |
| **Motion (IMU)** | *Levitate* (Upward wave) | `LEVITATE` | `/levitate` | Cool Blue breathing pulse (×3 cycles) |

---

## 🧠 TinyML Model Details

### 1. Keyword Spotting (KWS)
* **Input Feature**: $49 \times 13$ MFCC spectrogram with per-feature **Cepstral Mean Normalization (CMN)** across the temporal window to bridge the domain gap between training microphones and the on-board PDM microphone.
* **Network Topology**: `Conv2D(16) -> Conv2D(8) -> BatchNorm -> MaxPool -> GlobalAvgPool -> Dense(16) -> Dropout(0.3) -> Dense(3)` (~1,611 parameters).
* **Quantization**: Int8 weight quantization with Float32 I/O.
* **Classes**: `lumos` (0), `noise` (1), `wingardium` (2).
* **Decision Rules**:
  * Lumos: Confidence $\ge 0.73$ and margin over second class $> 0.50$.
  * Wingardium: Confidence $\ge 0.72$ and margin $> 0.45$.

### 2. Gesture Recognition
* **Input Data**: 6-axis raw IMU time-series (Accelerometer + Gyroscope) sampled at 119 Hz using the on-board LSM9DS1 sensor.
* **Quantization**: Fully quantized Int8 TFLite model.
* **Classes**: `idle`, `thrust`, `circle`, `levitate`.

### 3. Memory Footprint (Arduino SRAM)
* Gesture TFLite Arena: **20 KB** (~13 KB used)
* KWS TFLite Arena: **70 KB** (~62 KB used)
* Total Model RAM Budget: **90 KB** (Well within the 256 KB SRAM limit)

---

## 📁 Repository Structure

```
Lumos/
├── demo.mp4                    # Complete hardware demonstration recording
├── bridge.py                   # BLE-to-HTTP Python bridge script
├── Lumos_Deploy/               # Production Arduino firmware
│   ├── Lumos_Deploy.ino        # Main entrypoint (TDM inference & BLE server)
│   ├── gesture_model.h         # Quantized gesture model header
│   └── kws_model.h             # Quantized KWS model header
├── Lumos_TestDeploy/           # Debug firmware with serial confidence telemetry
│   ├── Lumos_TestDeploy.ino
│   ├── gesture_model.h
│   └── kws_model.h
├── Lumos_Capture/              # IMU gesture data recording firmware
│   └── Lumos_Capture.ino
├── ESP8266_Lumos/              # IoT Light receiver firmware
│   ├── ESP8266_Lumos.ino       # HTTP Server + WS2812B NeoPixel animations
│   └── lighttest/
│       └── lighttest.ino
├── kws_train/                  # KWS model training pipeline
│   ├── Lumos_KWS_Training.ipynb# End-to-end audio feature extraction & training
│   ├── DATASET_NOTE.md         # Audio collection & acoustic notes
│   ├── kws_model.h
│   └── kws_model.tflite
└── gesture_train/              # Gesture model training pipeline
    ├── Lumos_Gesture_Training.ipynb
    ├── circle.csv / thrust.csv / levitate.csv / idle.csv
    ├── gesture_model.h
    └── gesture_model.tflite
```

---

## 🚀 Getting Started

### 1. Arduino Firmware Flashing
1. Install required Arduino libraries via Library Manager:
   * `Arduino_TensorFlowLite`
   * `Arduino_LSM9DS1`
   * `ArduinoBLE`
   * `Adafruit_NeoPixel` (for ESP8266)
2. Open `Lumos_Deploy/Lumos_Deploy.ino` in Arduino IDE.
3. Select board **Arduino Nano 33 BLE** and upload.

### 2. ESP8266 Receiver Setup
1. Configure `WIFI_SSID` and `WIFI_PASS` in `ESP8266_Lumos/ESP8266_Lumos.ino`.
2. Connect WS2812B LED Ring data pin to `D2`.
3. Upload to ESP8266 and note the assigned IP address from Serial Monitor.

### 3. Run Python Bridge
```bash
pip install bleak requests
# Set ESP_IP in bridge.py to the ESP8266 IP
python bridge.py
```

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
