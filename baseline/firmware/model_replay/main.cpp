#include <Arduino.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <esp_timer.h>
#include <model_parameters.hpp>

namespace {
using namespace parameters;

char inputLine[window * 5 + 4];
size_t lineLength = 0;
bool lineTooLong = false;

bool parseWindow(const char* cursor, uint16_t (&samples)[window]) {
  if (cursor[0] != 'R' || cursor[1] != ',') {
    return false;
  }
  cursor += 2;
  for (int index = 0; index < window; ++index) {
    if (*cursor < '0' || *cursor > '9') {
      return false;
    }
    char* end = nullptr;
    const auto value = std::strtoul(cursor, &end, 10);
    const char separator = index == window - 1 ? '\0' : ',';
    if (value > 4095 || *end != separator) {
      return false;
    }
    samples[index] = static_cast<uint16_t>(value);
    cursor = end + 1;
  }
  return true;
}

void extractFeatures(const uint16_t (&samples)[window], float (&out)[features]) {
  double sum = 0;
  double sumSquared = 0;
  double successiveDifference = 0;
  unsigned zeros = 0;
  uint16_t sorted[window];
  for (int index = 0; index < window; ++index) {
    const double value = samples[index];
    sum += value;
    sumSquared += value * value;
    zeros += value == 0;
    if (index > 0) {
      successiveDifference += std::abs(value - samples[index - 1]);
    }
    sorted[index] = samples[index];
  }
  std::sort(sorted, sorted + window);
  const double mean = sum / window;
  constexpr double percentileIndex = 0.9 * (window - 1);
  constexpr int lower = static_cast<int>(percentileIndex);
  out[0] = mean;
  out[1] = std::sqrt(std::max(0.0, sumSquared / window - mean * mean));
  out[2] = sorted[lower] + (percentileIndex - lower) * (sorted[lower + 1] - sorted[lower]);
  out[3] = successiveDifference / (window - 1);
  out[4] = static_cast<double>(zeros) / window;
}

template <size_t Count>
float dot(const float (&weights)[Count], const float (&values)[Count], float bias) {
  for (size_t index = 0; index < Count; ++index) {
    bias += weights[index] * values[index];
  }
  return bias;
}

void softmax(float (&values)[classes]) {
  const float maximum = *std::max_element(values, values + classes);
  float sum = 0;
  for (float& value : values) {
    value = std::exp(value - maximum);
    sum += value;
  }
  for (float& value : values) {
    value /= sum;
  }
}

int predict(const float (&raw)[features], float (&probabilities)[classes]) {
  float scaled[features];
  for (int index = 0; index < features; ++index) {
    scaled[index] = (raw[index] - featureMean[index]) / featureScale[index];
  }

  float lda[classes];
  float mlp[classes];
  float activation[hidden];
  for (int index = 0; index < hidden; ++index) {
    activation[index] = std::max(0.0f, dot(hiddenWeights[index], scaled, hiddenBias[index]));
  }
  for (int index = 0; index < classes; ++index) {
    lda[index] = dot(ldaWeights[index], scaled, ldaBias[index]);
    mlp[index] = dot(outputWeights[index], activation, outputBias[index]);
  }
  softmax(lda);
  softmax(mlp);

  int node = 0;
  while (treeLeft[node] >= 0) {
    node = raw[treeFeature[node]] <= treeThreshold[node] ? treeLeft[node] : treeRight[node];
  }
  for (int index = 0; index < classes; ++index) {
    probabilities[index] = (lda[index] + treeProbability[node][index] + mlp[index]) / 3.0f;
  }
  return std::max_element(probabilities, probabilities + classes) - probabilities;
}

void reply(const char* line) {
  uint16_t samples[window];
  if (!parseWindow(line, samples)) {
    Serial.println("ERROR,expected one 200-sample replay window");
    return;
  }
  float raw[features];
  float probabilities[classes];
  const auto started = esp_timer_get_time();
  extractFeatures(samples, raw);
  const auto extracted = esp_timer_get_time();
  const int prediction = predict(raw, probabilities);
  const auto finished = esp_timer_get_time();
  Serial.print("REPLAY");
  for (const float feature : raw) {
    Serial.printf(",%.9g", static_cast<double>(feature));
  }
  for (const float probability : probabilities) {
    Serial.printf(",%.9g", static_cast<double>(probability));
  }
  Serial.printf(",%d,%lu,%lu,%lu\n", prediction,
                static_cast<unsigned long>(extracted - started),
                static_cast<unsigned long>(finished - extracted),
                static_cast<unsigned long>(ESP.getFreeHeap()));
}
}

void setup() {
  Serial.setRxBufferSize(sizeof(inputLine));
  Serial.begin(460800);
}

void loop() {
  while (Serial.available()) {
    const int value = Serial.read();
    if (value == '\n') {
      if (lineTooLong) {
        Serial.println("ERROR,replay line too long");
      } else {
        inputLine[lineLength] = '\0';
        reply(inputLine);
      }
      lineLength = 0;
      lineTooLong = false;
    } else if (value != '\r' && !lineTooLong) {
      if (lineLength + 1 < sizeof(inputLine)) {
        inputLine[lineLength++] = static_cast<char>(value);
      } else {
        lineTooLong = true;
      }
    }
  }
  delay(1);
}
