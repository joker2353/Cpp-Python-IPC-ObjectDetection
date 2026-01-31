# IPC Project - YOLOv5 & Shared Memory

This project performs object detection using C++ and Python via Shared Memory.

## Overview

1. **Producer (C++)**: 
   - Reads image or webcam.
   - Runs YOLOv5 object detection.
   - Writes processed frame to Shared Memory.

2. **Consumer (Python)**:
   - Reads frame from Shared Memory.
   - Displays the result in a window.

## How It Works (Flowchart)

```mermaid
flowchart TD
    subgraph PRODUCER ["C++ PRODUCER"]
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

### Step 1: Compile Producer (C++)
You need to compile `producer_windows.cpp`.
*   **Compiler**: Visual Studio or MinGW (g++).
*   **Requirement**: OpenCV libraries must be linked.

### Step 2: Run Producer
Execute the compiled file:
```cmd
producer_windows.exe
```
*Select option 1 for Webcam or 2 for Image File.*

### Step 3: Run Consumer (Python)
In a separate terminal:
```cmd
python consumer_windows.py
```

## Requirements
*   **C++**: OpenCV installed.
*   **Python**: `pip install opencv-python numpy`
*   **Model**: `yolov5s.onnx` must be in the same folder.
