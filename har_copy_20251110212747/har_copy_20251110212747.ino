/*
 * HAR (Human Activity Recognition) Inference
 * v19.0 - Direct MPU6050 (Wire only) + TensorFlowLite_ESP32 v1.0.0
 *
 * - Core 1: Sensor read + feature extraction + ML inference
 * - Core 0: Wi-Fi + WebSocket streaming
 */

// -------------------- Includes --------------------
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <ESPmDNS.h>
#include <Wire.h>

// TensorFlowLite (v1.0.0) Includes
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "har_model.h"   // <-- Your TFLite model as C array

// -------------------- Wi-Fi --------------------
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";
const char* mdns_hostname = "har-sensor";

AsyncWebServer server(80);
AsyncWebSocket ws("/ws");

// -------------------- RTOS --------------------
QueueHandle_t predictionQueue;
TaskHandle_t inferenceTaskHandle;
TaskHandle_t networkTaskHandle;

// -------------------- TensorFlow Lite globals --------------------
namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;

  constexpr int kTensorArenaSize = 8 * 1024;
  alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

  TfLiteTensor* model_input = nullptr;
  TfLiteTensor* model_output = nullptr;
}

// -------------------- HAR CONFIG --------------------
const int kNumActivities = 6;
const char* kActivities[kNumActivities] = {
  "Activity 0","Activity 1","Activity 2",
  "Activity 3","Activity 4","Activity 5"
};

const int kWindowSize = 40; // 2s @ 20Hz
const int kNumFeatures = 4; // ax ay az acc_mag
const int kNumStats = 6;
const int kNumInputFeatures = kNumFeatures * kNumStats;

// *** Replace these with your scaler mean/std from Python ***
const float scaler_means[kNumFeatures]   = {0.1, 0.2, 0.3, 9.8};
const float scaler_stddevs[kNumFeatures] = {1.5, 1.4, 1.3, 0.5};

// -------------------- MPU6050 DIRECT I2C --------------------
#define MPU6050_ADDR 0x68

void mpu6050_write(uint8_t reg, uint8_t val)
{
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

void mpu6050_init()
{
  Wire.begin();
  mpu6050_write(0x6B, 0x00); // Wake up
  mpu6050_write(0x1C, 0x00); // ±2g accel
  mpu6050_write(0x1B, 0x00); // ±250 deg/s gyro
}

void readMPU6050(float &ax, float &ay, float &az)
{
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU6050_ADDR, 6, true);

  int16_t rawX = Wire.read() << 8 | Wire.read();
  int16_t rawY = Wire.read() << 8 | Wire.read();
  int16_t rawZ = Wire.read() << 8 | Wire.read();

  ax = rawX / 16384.0;
  ay = rawY / 16384.0;
  az = rawZ / 16384.0;
}

// -------------------- Statistical Functions --------------------
float calc_mean(float d[], int n){ float s=0; for(int i=0;i<n;i++) s+=d[i]; return s/n; }
float calc_std(float d[], int n){ float m=calc_mean(d,n), s=0; for(int i=0;i<n;i++) s+=(d[i]-m)*(d[i]-m); return sqrt(s/n); }
float calc_max(float d[], int n){ float m=d[0]; for(int i=1;i<n;i++)if(d[i]>m)m=d[i]; return m; }
float calc_min(float d[], int n){ float m=d[0]; for(int i=1;i<n;i++)if(d[i]<m)m=d[i]; return m; }

void sort(float a[], int n){
  for(int i=0;i<n-1;i++)
    for(int j=0;j<n-i-1;j++)
      if(a[j]>a[j+1]) std::swap(a[j],a[j+1]);
}
float calc_median(float d[], int n){ float x[n]; memcpy(x,d,n*sizeof(float)); sort(x,n); return (x[n/2-1]+x[n/2])/2.0; }
float calc_iqr(float d[], int n){ float x[n]; memcpy(x,d,n*sizeof(float)); sort(x,n); return x[(3*n)/4]-x[n/4]; }

// -------------------- Core 1: Inference Task --------------------
void inferenceTask(void *param)
{
  float data[kWindowSize][kNumFeatures];
  int idx = 0;

  Serial.println("Inference task running on Core 1");

  for(;;)
  {
    if(idx < kWindowSize)
    {
      float ax,ay,az;
      readMPU6050(ax,ay,az);
      float mag = sqrt(ax*ax + ay*ay + az*az);

      data[idx][0] = (ax - scaler_means[0]) / scaler_stddevs[0];
      data[idx][1] = (ay - scaler_means[1]) / scaler_stddevs[1];
      data[idx][2] = (az - scaler_means[2]) / scaler_stddevs[2];
      data[idx][3] = (mag - scaler_means[3]) / scaler_stddevs[3];

      idx++;
      vTaskDelay(pdMS_TO_TICKS(50)); // 20 Hz
    }
    else
    {
      float feat[kNumInputFeatures];
      int fi=0;

      for(int f=0; f<kNumFeatures; f++)
      {
        float arr[kWindowSize];
        for(int i=0;i<kWindowSize;i++) arr[i]=data[i][f];

        feat[fi++] = calc_mean(arr,kWindowSize);
        feat[fi++] = calc_std(arr,kWindowSize);
        feat[fi++] = calc_max(arr,kWindowSize);
        feat[fi++] = calc_min(arr,kWindowSize);
        feat[fi++] = calc_median(arr,kWindowSize);
        feat[fi++] = calc_iqr(arr,kWindowSize);
      }

      if(model_input->type == kTfLiteInt8)
      {
        for(int i=0;i<kNumInputFeatures;i++)
        {
          int32_t q = lroundf(feat[i] / model_input->params.scale) +
                      model_input->params.zero_point;
          q = constrain(q, -128, 127);
          model_input->data.int8[i] = (int8_t)q;
        }
      }

      interpreter->Invoke();

      float probs[kNumActivities];
      int best = 0;
      float bestp = -1;

      for(int i=0;i<kNumActivities;i++)
      {
        probs[i] = (model_output->data.int8[i]-model_output->params.zero_point) *
                    model_output->params.scale;
        if(probs[i] > bestp){ bestp = probs[i]; best = i; }
      }

      char out[100];
      snprintf(out,sizeof(out),
        "{\"activity\":\"%s\",\"confidence\":%.4f}",kActivities[best],bestp);
      xQueueSend(predictionQueue,out,pdMS_TO_TICKS(10));

      idx = 0;
    }
  }
}

// -------------------- Core 0: WebSocket Network Task --------------------
void networkTask(void *param)
{
  WiFi.begin(ssid,password);
  while(WiFi.status()!=WL_CONNECTED){ delay(500); Serial.print("."); }

  Serial.printf("\nConnected, IP: %s\n", WiFi.localIP().toString().c_str());

  MDNS.begin(mdns_hostname);
  ws.onEvent([](AsyncWebSocket*, AsyncWebSocketClient* c, AwsEventType t,
                void*, uint8_t*, size_t){
    if(t == WS_EVT_CONNECT) Serial.printf("Client %u connected\n",c->id());
  });

  server.addHandler(&ws);
  server.begin();

  char buf[100];

  for(;;)
  {
    if(xQueueReceive(predictionQueue,buf,pdMS_TO_TICKS(5)) == pdPASS)
      ws.textAll(buf);

    ws.cleanupClients();
    vTaskDelay(pdMS_TO_TICKS(1));
  }
}

// -------------------- SETUP --------------------
void setup()
{
  Serial.begin(115200);

  mpu6050_init();

  static tflite::MicroErrorReporter microErr;
  error_reporter = &microErr;

  model = tflite::GetModel(har_model_tflite);

  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddSoftmax();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  interpreter->AllocateTensors();
  model_input  = interpreter->input(0);
  model_output = interpreter->output(0);

  predictionQueue = xQueueCreate(5,100);

  xTaskCreatePinnedToCore(networkTask,"Network",10000,NULL,1,&networkTaskHandle,0);
  xTaskCreatePinnedToCore(inferenceTask,"Inference",10000,NULL,2,&inferenceTaskHandle,1);

  Serial.println("System ready.");
}

// -------------------- LOOP --------------------
void loop(){ vTaskDelay(pdMS_TO_TICKS(1000)); }
