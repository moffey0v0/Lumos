#include <Adafruit_NeoPixel.h>

#define LED_PIN   D2
#define LED_COUNT 7

Adafruit_NeoPixel ring(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);

void setup() {
  ring.begin();
  ring.setBrightness(100);
  ring.fill(ring.Color(255, 200, 120));  // 暖白色
  ring.show();
}

void loop() {}