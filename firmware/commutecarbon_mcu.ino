/*
 * CommuteCarbon TinyML Firmware Sketch
 * Target: Arduino Nano 33 BLE Sense (nRF52840 ARM Cortex-M4F @ 64 MHz, 256 KB SRAM, 1 MB Flash)
 *         Compatible with ESP32 / LiteRT Micro (TFLite Micro).
 *
 * Pipeline:
 *   1. Samples 6-axis IMU (LSM9DS1) at 50 Hz into a 250-sample (5.0s) circular ring buffer.
 *   2. Every 125 samples (2.5s hop, 50% overlap), extracts 34 orientation-invariant time + FFT features
 *      from a_mag = sqrt(ax^2 + ay^2 + az^2) and g_mag = sqrt(gx^2 + gy^2 + gz^2).
 *   3. Standardizes & quantizes features into int8_t input tensor and runs INT8 LiteRT Micro inference.
 *   4. Applies a 12-hop (30-second) rolling majority-vote smoother to suppress junction/traffic flicker.
 */

#include <Arduino.h>
#include <Arduino_LSM9DS1.h>
#include <math.h>

#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

namespace {

constexpr int kSampleRateHz = 50;
constexpr unsigned long kSampleIntervalMs = 1000 / kSampleRateHz;  // 20 ms
constexpr int kWindowSamples = 250;                                // 5.0 seconds
constexpr int kHopSamples = 125;                                   // 2.5 seconds (50% overlap)
constexpr int kNumFeatures = 34;
constexpr int kNumClasses = 5;
constexpr int kSmoothHops = 12;                                    // 30-second majority vote

// Model input quantization & training-split feature scaler (from artifacts/scaler_params.json)
constexpr float kInputScale = 0.040874049f;
constexpr int kInputZeroPoint = -20;
constexpr float kClipMin = -6.0f;
constexpr float kClipMax = 6.0f;

const char* kClassNames[kNumClasses] = {"Still", "Walk", "Bus", "Metro", "Car_Auto"};

constexpr float kFeatMean[kNumFeatures] = {
    0.49005669f, 0.53224379f, 0.78828222f, 1.00053918f, 2.20084667f, 2.19204283f, 2.48839855f,
    0.23759739f, 3.96976709f, 2.95905900f, 0.68260735f, 0.73750091f, 2.25312972f, 2.04864740f,
    1.73515916f, 0.81818193f, 0.29663569f, 0.33187255f, 0.20258999f, 0.23944132f, 0.37006164f,
    0.50965965f, 1.27603316f, 1.29428959f, 1.50606537f, 0.21847084f, 1.38709140f, 1.43128121f,
    0.69293505f, 0.59204650f, 0.97957510f, 0.88166642f, 0.65678549f, 0.39090291f};

constexpr float kFeatStd[kNumFeatures] = {
    0.60287106f, 0.65361297f, 0.82884204f, 0.99038631f, 1.38881171f, 1.46725941f, 1.49389517f,
    0.13506232f, 4.61022520f, 2.65810442f, 0.13697879f, 1.10508001f, 2.47071266f, 2.36625099f,
    2.21610641f, 1.52860236f, 0.44332725f, 0.46863523f, 0.28620884f, 0.35943356f, 0.49324888f,
    0.58152384f, 1.10393631f, 1.11298800f, 1.19244766f, 0.11384433f, 2.82059145f, 1.89494622f,
    0.12659356f, 0.87900954f, 1.59326446f, 1.54109383f, 1.20213962f, 0.77673239f};

// Tensor Arena strictly <= 64 KB SRAM (12 KB accommodates the 6.6 KB estimated arena + CMSIS-NN scratch)
constexpr int kTensorArenaSize = 12 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// Ring buffers for 5s IMU magnitudes
float a_mag_ring[kWindowSamples];
float g_mag_ring[kWindowSamples];
int ring_head = 0;
int total_samples = 0;
int samples_since_hop = 0;

// 30s majority-vote history
int vote_ring[kSmoothHops];
int vote_count = 0;
int vote_head = 0;

unsigned long last_sample_ms = 0;

// Simple insertion sort copy for quartile/percentile estimation on 250 floats
void compute_quantiles_sorted(const float* src, int n, float& out_iqr, float& out_p90_p10) {
  float tmp[kWindowSamples];
  for (int i = 0; i < n; ++i) tmp[i] = src[i];
  for (int i = 1; i < n; ++i) {
    float key = tmp[i];
    int j = i - 1;
    while (j >= 0 && tmp[j] > key) {
      tmp[j + 1] = tmp[j];
      --j;
    }
    tmp[j + 1] = key;
  }
  auto interp_q = [&](float q) -> float {
    float pos = q * (n - 1);
    int lo = static_cast<int>(pos);
    int hi = min(n - 1, lo + 1);
    float frac = pos - lo;
    return tmp[lo] * (1.0f - frac) + tmp[hi] * frac;
  };
  out_iqr = interp_q(0.75f) - interp_q(0.25f);
  out_p90_p10 = interp_q(0.90f) - interp_q(0.10f);
}

void extract_channel_features(const float* ring, int head, bool include_raw_gyro_mean_rms,
                              float* out_feats, int& offset) {
  float w[kWindowSamples];
  double sum = 0.0;
  double sum_sq = 0.0;
  for (int i = 0; i < kWindowSamples; ++i) {
    float v = ring[(head + i) % kWindowSamples];
    w[i] = v;
    sum += v;
    sum_sq += static_cast<double>(v) * v;
  }
  float mean = static_cast<float>(sum / kWindowSamples);
  float rms = static_cast<float>(sqrt(sum_sq / kWindowSamples));

  if (include_raw_gyro_mean_rms) {
    out_feats[offset++] = log1pf(mean);
    out_feats[offset++] = log1pf(rms);
  }

  float wc[kWindowSamples];
  double var_sum = 0.0;
  float max_abs = 0.0f;
  for (int i = 0; i < kWindowSamples; ++i) {
    wc[i] = w[i] - mean;
    var_sum += static_cast<double>(wc[i]) * wc[i];
    max_abs = max(max_abs, fabsf(wc[i]));
  }
  float std_val = static_cast<float>(sqrt(var_sum / kWindowSamples));
  float iqr = 0.0f, p90_p10 = 0.0f;
  compute_quantiles_sorted(wc, kWindowSamples, iqr, p90_p10);

  double j_abs_sum = 0.0, j_sq_sum = 0.0;
  for (int i = 0; i < kWindowSamples - 1; ++i) {
    float j = (w[i + 1] - w[i]) * kSampleRateHz;
    j_abs_sum += fabsf(j);
    j_sq_sum += static_cast<double>(j) * j;
  }
  float j_mean = static_cast<float>(j_abs_sum / (kWindowSamples - 1));
  float j_rms = static_cast<float>(sqrt(j_sq_sum / (kWindowSamples - 1)));
  double j_var_sum = 0.0;
  for (int i = 0; i < kWindowSamples - 1; ++i) {
    float d = fabsf((w[i + 1] - w[i]) * kSampleRateHz) - j_mean;
    j_var_sum += static_cast<double>(d) * d;
  }
  float j_std = static_cast<float>(sqrt(j_var_sum / (kWindowSamples - 1)));

  int zc = 0;
  for (int i = 1; i < kWindowSamples; ++i) {
    if ((wc[i] >= 0.0f) != (wc[i - 1] >= 0.0f)) ++zc;
  }
  float zcr = static_cast<float>(zc) / (kWindowSamples - 1);

  // Real DFT bins k = 1 .. N/2 (125 bins, 0.2 Hz resolution)
  constexpr int kBins = kWindowSamples / 2;
  float power[kBins];
  double total_power = 0.0;
  int dom_k = 1;
  float max_p = -1.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;

  for (int k = 1; k <= kBins; ++k) {
    double re = 0.0, im = 0.0;
    double step = 2.0 * M_PI * k / kWindowSamples;
    for (int n = 0; n < kWindowSamples; ++n) {
      double angle = step * n;
      re += wc[n] * cos(angle);
      im -= wc[n] * sin(angle);
    }
    float p = static_cast<float>(re * re + im * im);
    power[k - 1] = p;
    total_power += p;
    if (p > max_p) {
      max_p = p;
      dom_k = k;
    }
    float freq = static_cast<float>(k) * kSampleRateHz / kWindowSamples;
    if (freq >= 0.2f && freq < 0.8f) b0 += p;
    else if (freq >= 0.8f && freq < 3.0f) b1 += p;
    else if (freq >= 3.0f && freq < 8.0f) b2 += p;
    else if (freq >= 8.0f && freq < 16.0f) b3 += p;
    else if (freq >= 16.0f && freq <= 25.0f) b4 += p;
  }

  float dom_freq = (total_power > 1e-12) ? (static_cast<float>(dom_k) * kSampleRateHz / kWindowSamples) : 0.0f;
  float spec_energy = (total_power > 1e-12) ? log1pf(static_cast<float>(total_power / kWindowSamples)) : 0.0f;
  double ent = 0.0;
  if (total_power > 1e-12) {
    for (int k = 0; k < kBins; ++k) {
      double pk = power[k] / total_power;
      ent -= pk * (log(pk + 1e-12) / log(2.0));
    }
    ent /= (log(static_cast<double>(kBins)) / log(2.0));
  }

  out_feats[offset++] = log1pf(std_val);
  out_feats[offset++] = log1pf(iqr);
  out_feats[offset++] = log1pf(p90_p10);
  out_feats[offset++] = log1pf(max_abs);
  out_feats[offset++] = log1pf(j_mean);
  out_feats[offset++] = log1pf(j_std);
  out_feats[offset++] = log1pf(j_rms);
  out_feats[offset++] = zcr;
  out_feats[offset++] = dom_freq;
  out_feats[offset++] = spec_energy;
  out_feats[offset++] = static_cast<float>(ent);
  out_feats[offset++] = log1pf(b0 / kWindowSamples);
  out_feats[offset++] = log1pf(b1 / kWindowSamples);
  out_feats[offset++] = log1pf(b2 / kWindowSamples);
  out_feats[offset++] = log1pf(b3 / kWindowSamples);
  out_feats[offset++] = log1pf(b4 / kWindowSamples);
}

int majority_vote(int raw_pred) {
  vote_ring[vote_head] = raw_pred;
  vote_head = (vote_head + 1) % kSmoothHops;
  if (vote_count < kSmoothHops) ++vote_count;

  int counts[kNumClasses] = {0};
  for (int i = 0; i < vote_count; ++i) {
    counts[vote_ring[i]]++;
  }
  int best_c = raw_pred;
  int best_n = counts[raw_pred];
  for (int c = 0; c < kNumClasses; ++c) {
    if (counts[c] > best_n) {
      best_n = counts[c];
      best_c = c;
    }
  }
  return best_c;
}

}  // namespace

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}

  if (!IMU.begin()) {
    Serial.println("ERROR: Failed to initialize LSM9DS1 IMU.");
    while (true) { delay(1000); }
  }

  model = tflite::GetModel(g_commutecarbon_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: Model schema version mismatch.");
    while (true) { delay(1000); }
  }

  static tflite::MicroMutableOpResolver<2> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors() failed.");
    while (true) { delay(1000); }
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  Serial.println("CommuteCarbon TinyML ready (50 Hz IMU, INT8 LiteRT Micro).");
}

void loop() {
  unsigned long now_ms = millis();
  if (now_ms - last_sample_ms < kSampleIntervalMs) return;
  last_sample_ms = now_ms;

  float ax_g = 0.0f, ay_g = 0.0f, az_g = 1.0f;
  float gx_dps = 0.0f, gy_dps = 0.0f, gz_dps = 0.0f;
  if (IMU.accelerationAvailable()) IMU.readAcceleration(ax_g, ay_g, az_g);
  if (IMU.gyroscopeAvailable()) IMU.readGyroscope(gx_dps, gy_dps, gz_dps);

  // Convert Arduino LSM9DS1 units (g -> m/s^2, deg/s -> rad/s)
  constexpr float kG = 9.80665f;
  constexpr float kDeg2Rad = 0.0174532925f;
  float ax = ax_g * kG, ay = ay_g * kG, az = az_g * kG;
  float gx = gx_dps * kDeg2Rad, gy = gy_dps * kDeg2Rad, gz = gz_dps * kDeg2Rad;

  a_mag_ring[ring_head] = sqrtf(ax * ax + ay * ay + az * az);
  g_mag_ring[ring_head] = sqrtf(gx * gx + gy * gy + gz * gz);
  ring_head = (ring_head + 1) % kWindowSamples;
  if (total_samples < kWindowSamples) ++total_samples;
  ++samples_since_hop;

  if (total_samples == kWindowSamples && samples_since_hop >= kHopSamples) {
    samples_since_hop = 0;

    float feats[kNumFeatures];
    int offset = 0;
    extract_channel_features(a_mag_ring, ring_head, false, feats, offset);
    extract_channel_features(g_mag_ring, ring_head, true, feats, offset);

    for (int i = 0; i < kNumFeatures; ++i) {
      float z = (feats[i] - kFeatMean[i]) / kFeatStd[i];
      z = max(kClipMin, min(kClipMax, z));
      int32_t q = static_cast<int32_t>(roundf(z / kInputScale)) + kInputZeroPoint;
      input_tensor->data.int8[i] = static_cast<int8_t>(max(-128, min(127, q)));
    }

    unsigned long t0 = micros();
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("ERROR: Invoke() failed.");
      return;
    }
    unsigned long infer_us = micros() - t0;

    int raw_pred = 0;
    int8_t best_score = output_tensor->data.int8[0];
    for (int c = 1; c < kNumClasses; ++c) {
      if (output_tensor->data.int8[c] > best_score) {
        best_score = output_tensor->data.int8[c];
        raw_pred = c;
      }
    }
    float confidence = (best_score - output_tensor->params.zero_point) * output_tensor->params.scale;
    int smoothed_pred = majority_vote(raw_pred);

    Serial.print("raw=");
    Serial.print(kClassNames[raw_pred]);
    Serial.print(" conf=");
    Serial.print(confidence * 100.0f, 1);
    Serial.print("% smoothed=");
    Serial.print(kClassNames[smoothed_pred]);
    Serial.print(" infer_us=");
    Serial.println(infer_us);
  }
}
