#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <windows.h>

using namespace cv;
using namespace cv::dnn;
using namespace std;

const char* SHM_NAME = "Global\\YoloIPC_SharedMemory";
const int INPUT_WIDTH = 640;
const int INPUT_HEIGHT = 640;
const int CHANNELS = 3;
const size_t IMAGE_SIZE = INPUT_WIDTH * INPUT_HEIGHT * CHANNELS;
const size_t SHM_SIZE = IMAGE_SIZE + 1;
const float CONF_THRESHOLD = 0.45f;
const float NMS_THRESHOLD = 0.50f;

const vector<string> CLASS_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

struct Detection {
    int class_id;
    float confidence;
    Rect box;
};

Mat preprocess_image(const Mat& input) {
    Mat blob;
    dnn::blobFromImage(input, blob, 1.0/255.0, Size(INPUT_WIDTH, INPUT_HEIGHT), Scalar(), true, false, CV_32F);
    return blob;
}

vector<Detection> postprocess_output(const Mat& output, int orig_width, int orig_height) {
    vector<Detection> detections;
    vector<int> class_ids;
    vector<float> confidences;
    vector<Rect> boxes;

    float x_factor = static_cast<float>(orig_width) / INPUT_WIDTH;
    float y_factor = static_cast<float>(orig_height) / INPUT_HEIGHT;

    const float* data = (float*)output.data;
    const int dimensions = output.size[2];
    const int rows = output.size[1];

    for (int i = 0; i < rows; ++i) {
        const float* row = data + i * dimensions;
        float confidence = row[4];

        if (confidence >= CONF_THRESHOLD) {
            const float* classes_scores = row + 5;
            Mat scores(1, CLASS_NAMES.size(), CV_32FC1, (void*)classes_scores);
            Point class_id_point;
            double max_class_score;
            minMaxLoc(scores, 0, &max_class_score, 0, &class_id_point);

            if (max_class_score > CONF_THRESHOLD) {
                float x = row[0];
                float y = row[1];
                float w = row[2];
                float h = row[3];

                int left = static_cast<int>((x - 0.5 * w) * x_factor);
                int top = static_cast<int>((y - 0.5 * h) * y_factor);
                int width = static_cast<int>(w * x_factor);
                int height = static_cast<int>(h * y_factor);

                class_ids.push_back(class_id_point.x);
                confidences.push_back(confidence);
                boxes.push_back(Rect(left, top, width, height));
            }
        }
    }

    vector<int> nms_result;
    dnn::NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD, nms_result);

    for (int idx : nms_result) {
        Detection det;
        det.class_id = class_ids[idx];
        det.confidence = confidences[idx];
        det.box = boxes[idx];
        detections.push_back(det);
    }

    return detections;
}

void draw_detections(Mat& frame, const vector<Detection>& detections) {
    for (const auto& det : detections) {
        Rect box = det.box;
        int class_id = det.class_id;

        Scalar color(0, 255, 0);
        rectangle(frame, box, color, 2);

        string label = CLASS_NAMES[class_id] + ": " + to_string(det.confidence).substr(0, 4);
        int baseLine;
        Size label_size = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        int top = max(box.y, label_size.height);
        
        rectangle(frame, Point(box.x, top - label_size.height - 5), Point(box.x + label_size.width, top), color, FILLED);
        putText(frame, label, Point(box.x, top - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
    }
}

int main() {
    try {
        cout << "YOLOv5 IPC PRODUCER" << endl;
        cout << "1. Webcam" << endl;
        cout << "2. Image File" << endl;
        cout << "Choice: ";
        
        string choice_str;
        getline(cin, choice_str);
        bool use_webcam = (choice_str != "2");
        
        VideoCapture cap;
        Mat image_input;

        if (use_webcam) {
            cap.open(0);
            if (!cap.isOpened()) return -1;
        } else {
            cout << "Image Path: ";
            string path;
            getline(cin, path);
            if (path.front() == '"') path.erase(0, 1);
            if (path.back() == '"') path.pop_back();
            image_input = imread(path);
            if (image_input.empty()) return -1;
        }

        Net net = readNetFromONNX("yolov5s.onnx");
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);

        HANDLE hMapFile = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, SHM_SIZE, SHM_NAME);
        if (!hMapFile) return -1;

        unsigned char* shm_ptr = (unsigned char*)MapViewOfFile(hMapFile, FILE_MAP_ALL_ACCESS, 0, 0, SHM_SIZE);
        if (!shm_ptr) { CloseHandle(hMapFile); return -1; }

        shm_ptr[0] = 0; 
        cout << "Producer running..." << endl;

        Mat frame, resized_frame;
        
        while (true) {
            if (use_webcam) {
                cap >> frame;
                if (frame.empty()) break;
            } else {
                frame = image_input.clone();
                Sleep(33);
            }

            Mat blob = preprocess_image(frame);
            net.setInput(blob);
            Mat output = net.forward();
            
            vector<Detection> detections = postprocess_output(output, frame.cols, frame.rows);
            draw_detections(frame, detections);

            resize(frame, resized_frame, Size(INPUT_WIDTH, INPUT_HEIGHT));
            Mat rgb_frame;
            cvtColor(resized_frame, rgb_frame, COLOR_BGR2RGB);

            while (shm_ptr[0] != 0) Sleep(1);

            memcpy(shm_ptr + 1, rgb_frame.data, IMAGE_SIZE);
            shm_ptr[0] = 1;

            if (waitKey(1) == 'q') break;
        }

        UnmapViewOfFile(shm_ptr);
        CloseHandle(hMapFile);
        return 0;

    } catch (...) {
        return -1;
    }
}
