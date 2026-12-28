// USB serial smoke test for a standalone development board.
// The sketch leaves ADC and actuator pins untouched.

#include <Arduino.h>

namespace {
constexpr unsigned long intervalMs = 1000;
unsigned long lastLineMs = 0;
unsigned long sequence = 0;
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  const unsigned long now = millis();
  if (now - lastLineMs >= intervalMs) {
    lastLineMs = now;
    Serial.print("SERIAL_SMOKE,");
    Serial.print(sequence++);
    Serial.print(',');
    Serial.println(now);
  }
}
