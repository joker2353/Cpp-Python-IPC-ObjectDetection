#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <windows.h>
#include <stdio.h>

using namespace cv;
using namespace cv::dnn;

const char* SHM_NAME = "Global\\YoloIPC_SharedMemory";
#define INPUT_WIDTH 640
#define INPUT_HEIGHT 640
#define CHANNELS 3
#define IMAGE_SIZE (INPUT_WIDTH * INPUT_HEIGHT * CHANNELS)
#define SHM_SIZE (IMAGE_SIZE + 1)
#define CONF_THRESHOLD 0.45f
#define NMS_THRESHOLD 0.50f
#define CLASS_COUNT 80

const char* CLASS_NAMES[] = {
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

typedef struct {
    int class_id;
    float confidence;
    Rect box;
} Detection;

int main() {
    char choice_str[10];
    int use_webcam = 0;
    char image_path[256];
    VideoCapture cap;
    Mat image_input, frame, blob, output, resized_frame, rgb_frame;
    Net net;
    HANDLE hMapFile;
    unsigned char* shm_ptr;
    int frame_count = 0;
    
    printf("YOLOv5 IPC PRODUCER (C Style)\n");
    printf("1. Webcam\n");
    printf("2. Image File\n");
    printf("Choice: ");
    
    if (fgets(choice_str, sizeof(choice_str), stdin)) {
        if (choice_str[0] != '2') use_webcam = 1;
    }

    if (use_webcam) {
        cap.open(0);
        if (!cap.isOpened()) {
            printf("Error: Cannot open webcam\n");
            return -1;
        }
    } else {
        printf("Image Path: ");
        if (fgets(image_path, sizeof(image_path), stdin)) {
          
            size_t len = strlen(image_path);
            if (len > 0 && image_path[len-1] == '\n') image_path[len-1] = '\0';
            
        
            if (image_path[0] == '"') {
                memmove(image_path, image_path + 1, strlen(image_path));
                len = strlen(image_path);
                if (len > 0 && image_path[len-1] == '"') image_path[len-1] = '\0';
            }
            
            image_input = imread(image_path);
            if (image_input.empty()) {
                printf("Error: Cannot read image\n");
                return -1;
            }
        }
    }

 
    net = readNetFromONNX("yolov5s.onnx");
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    
    hMapFile = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, SHM_SIZE, SHM_NAME);
    if (!hMapFile) {
        printf("Error: Shared Memory failed\n");
        return -1;
    }

    shm_ptr = (unsigned char*)MapViewOfFile(hMapFile, FILE_MAP_ALL_ACCESS, 0, 0, SHM_SIZE);
    if (!shm_ptr) {
        CloseHandle(hMapFile);
        return -1;
    }

    shm_ptr[0] = 0; 
    printf("Producer running...\n");

    while (1) {
        if (use_webcam) {
            cap >> frame;
            if (frame.empty()) break;
        } else {
            frame = image_input.clone();
            Sleep(33);
        }

      
        dnn::blobFromImage(frame, blob, 1.0/255.0, Size(INPUT_WIDTH, INPUT_HEIGHT), Scalar(), true, false, CV_32F);
        net.setInput(blob);
        output = net.forward();
        
        floatx_factor = (float)frame.cols / INPUT_WIDTH;
        float y_factor = (float)frame.rows / INPUT_HEIGHT;
        float* data = (float*)output.data;
        int rows = output.size[1];
        
        std::vector<int> class_ids;
        std::vector<float> confidences;
        std::vector<Rect> boxes;

        for (int i = 0; i < rows; ++i) {
            float* row = data + i * 85;
            float confidence = row[4];

            if (confidence >= CONF_THRESHOLD) {
                float* classes_scores = row + 5;
                Mat scores(1, CLASS_COUNT, CV_32FC1, classes_scores);
                Point class_id_point;
                double max_class_score;
                minMaxLoc(scores, 0, &max_class_score, 0, &class_id_point);

                if (max_class_score > CONF_THRESHOLD) {
                    float x = row[0];
                    float y = row[1];
                    float w = row[2];
                    float h = row[3];
                    int left = (int)((x - 0.5 * w) * x_factor);
                    int top = (int)((y - 0.5 * h) * y_factor);
                    int width = (int)(w * x_factor);
                    int height = (int)(h * y_factor);

                    class_ids.push_back(class_id_point.x);
                    confidences.push_back(confidence);
                    boxes.push_back(Rect(left, top, width, height));
                }
            }
        }

        std::vector<int> nms_result;
        dnn::NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD, nms_result);

        for (size_t i = 0; i < nms_result.size(); ++i) {
            int idx = nms_result[i];
            Rect box = boxes[idx];
            int class_id = class_ids[idx];
            rectangle(frame, box, Scalar(0, 255, 0), 2);
            
            char label[64];
            sprintf(label, "%s: %.2f", CLASS_NAMES[class_id], confidences[idx]);
            putText(frame, label, Point(box.x, box.y - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
        }

        resize(frame, resized_frame, Size(INPUT_WIDTH, INPUT_HEIGHT));
        cvtColor(resized_frame, rgb_frame, COLOR_BGR2RGB);

        while (shm_ptr[0] != 0) Sleep(1);
        memcpy(shm_ptr + 1, rgb_frame.data, IMAGE_SIZE);
        shm_ptr[0] = 1;

        if (waitKey(1) == 'q') break;
    }

    UnmapViewOfFile(shm_ptr);
    CloseHandle(hMapFile);
    return 0;
}
