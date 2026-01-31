# IPC Project - YOLOv5 & Shared Memory

This project performs object detection using **C** and Python via Shared Memory.

## Overview

1.  **Producer (C-Style)**:
    *   File: `producer_windows.c`
    *   Reads image or webcam.
    *   Runs YOLOv5 object detection.
    *   Writes processed frame to Shared Memory.

2.  **Consumer (Python)**:
    *   Reads frame from Shared Memory.
    *   Displays the result in a window.

## How It Works (Flowchart)

```mermaid
flowchart TD
    subgraph PRODUCER ["C PRODUCER"]
        P1[Capture Image/Webcam] --> P2[YOLOv5 Inference]
        P2 --> P3[Draw Bounding Boxes]
        P3 --> P4{Wait: Flag == 0}
        P4 -->|Yes| P5[Write Frame to Shared Memory]
        P5 --> P6[Set Flag = 1]
        P6 --> P1
    end

    subgraph MEMORY ["SHARED MEMORY"]
        M1[Flag Byte]
        M2[Image Data]
    end

    subgraph CONSUMER ["PYTHON CONSUMER"]
        C1{Wait: Flag == 1} -->|Yes| C2[Read Frame]
        C2 --> C3[Display Window]
        C3 --> C4[Set Flag = 0]
        C4 --> C1
    end

    P5 --> M2
    P6 --> M1
    M1 -.-> C1
    M2 -.-> C2
    C4 -.-> M1
```

## How to Run

### Step 1: Compile Producer
Use a C++ compiler (Visual Studio or MinGW) because OpenCV libraries are C++.
The code usage is standard C (`printf`, `structs`, etc).

```cmd
g++ -x c++ producer_windows.c -o producer_windows.exe `pkg-config --cflags --libs opencv4`
```

### Step 2: Run Producer
```cmd
producer_windows.exe
```

### Step 3: Run Consumer
```cmd
python consumer_windows.py
```

## Requirements
*   **Compiler**: C++ compiler (required for OpenCV linkage).
*   **Python**: `pip install opencv-python numpy`.
*   **Model**: `yolov5s.onnx`.
