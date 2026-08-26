/*
 * ESP8266_Lumos.ino
 * 功能：监听 HTTP 请求，控制 WS2812B LED 环
 *   /on       → 渐亮暖白色，保持常亮
 *   /levitate → 缓慢蓝光脉冲 ×3，结束后熄灭
 *   /off      → 缓缓熄灭，关闭
 *
 * 3.3V 供电：MAX_BRIGHT 限制为 150，防止瞬间电流过大导致 ESP8266 复位
 * 渐变方式：直接缩放 RGB 值，不使用 setBrightness()
 *   （setBrightness(0) 会把内部像素数据清零，后续调亮无效，是已知 bug）
 */

#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <Adafruit_NeoPixel.h>

const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";

#define LED_PIN    D2
#define LED_COUNT  7
#define MAX_BRIGHT 150   // 3.3V 供电安全上限（5V 可改 255）

Adafruit_NeoPixel ring(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);
ESP8266WebServer server(80);

// 目标颜色（满亮度）
const uint8_t WW_R = 255, WW_G = 200, WW_B = 120;  // 暖白
const uint8_t BL_R =   0, BL_G = 100, BL_B = 255;  // 冷蓝

// 动画指令标志（HTTP handler 只写，loop() 读并执行）
volatile uint8_t cmd_pending = 0;   // 0=无  1=开灯  2=脉冲  3=关灯
uint8_t current_state = 0;          // 0=熄灭  1=白光常亮

// ── 工具：按比例填充颜色 ──────────────────────────────────────
// step: 0~100  对应 0%~100% 亮度，同时受 MAX_BRIGHT 限制
inline void fill_scaled(uint8_t r, uint8_t g, uint8_t b, int step) {
  uint8_t scale = (uint8_t)((uint32_t)MAX_BRIGHT * step / 100);
  ring.fill(ring.Color(
    (uint8_t)((uint32_t)r * scale / 255),
    (uint8_t)((uint32_t)g * scale / 255),
    (uint8_t)((uint32_t)b * scale / 255)
  ));
  ring.show();
}

// ── 动画函数（在 loop() 里调用）─────────────────────────────

void fade_in_white() {
  for (int s = 0; s <= 100; s += 3) {
    fill_scaled(WW_R, WW_G, WW_B, s);
    delay(8); yield();
  }
  fill_scaled(WW_R, WW_G, WW_B, 100);  // 确保结尾是满亮
  current_state = 1;
}

void fade_out() {
  if (current_state == 0) return;  // 灯已熄灭，无事发生
  for (int s = 100; s >= 0; s -= 3) {
    fill_scaled(WW_R, WW_G, WW_B, s);
    delay(8); yield();
  }
  ring.clear(); ring.show();
  current_state = 0;
}

void levitate_pulse() {
  for (int i = 0; i < 3; i++) {
    for (int s = 0; s <= 100; s += 3) {
      fill_scaled(BL_R, BL_G, BL_B, s);
      delay(10); yield();
    }
    delay(150); yield();
    for (int s = 100; s >= 0; s -= 3) {
      fill_scaled(BL_R, BL_G, BL_B, s);
      delay(10); yield();
    }
    if (i < 2) { delay(200); yield(); }
  }
  ring.clear(); ring.show();
  current_state = 0;
}

// ── HTTP 路由：只回包 + 设标志，不执行任何阻塞操作 ───────────

void setup() {
  Serial.begin(115200);
  ring.begin();
  ring.setBrightness(255);  // 亮度控制完全由 fill_scaled 负责
  ring.clear(); ring.show();

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("[WiFi] Connecting");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.print("\n[WiFi] IP: ");
  Serial.println(WiFi.localIP());

  server.on("/on",       []() { server.send(200, "text/plain", "LUMOS");    cmd_pending = 1; });
  server.on("/levitate", []() { server.send(200, "text/plain", "LEVITATE"); cmd_pending = 2; });
  server.on("/off",      []() { server.send(200, "text/plain", "NOX");      cmd_pending = 3; });

  server.begin();
  Serial.println("[HTTP] Server started");
}

void loop() {
  server.handleClient();

  if (cmd_pending) {
    uint8_t cmd = cmd_pending;
    cmd_pending = 0;
    if      (cmd == 1) fade_in_white();
    else if (cmd == 2) levitate_pulse();
    else if (cmd == 3) fade_out();
  }
}
