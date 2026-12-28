#include <Arduino.h>
#include <esp_timer.h>
#include <inttypes.h>

namespace {
constexpr uint8_t adcPin = 4;
constexpr uint64_t samplePeriodUs = 2000;
uint64_t nextSampleIndex = 0;
uint64_t startUs = 0;
}

void setup() {
  Serial.begin(460800);
  pinMode(adcPin, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(adcPin, ADC_11db);
  startUs = esp_timer_get_time();
}

void loop() {
  const uint64_t timestampUs = esp_timer_get_time();
  const uint64_t sampleIndex = (timestampUs - startUs) / samplePeriodUs;
  if (sampleIndex < nextSampleIndex) {
    return;
  }
  nextSampleIndex = sampleIndex + 1;
  const uint16_t value = analogRead(adcPin);
  Serial.printf("ADC1,%" PRIu64 ",%" PRIu64 ",%u\n",
                sampleIndex, timestampUs, static_cast<unsigned>(value));
}
