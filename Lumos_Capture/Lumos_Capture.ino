/*
 * Lumos_1_Capture.ino
 *
 * 功能：采集 IMU 数据并通过串口输出 CSV 格式，用于训练手势模型
 * 支持手势：idle / thrust / circle / levitate
 *
 * 使用方法：
 *   1. 打开串口监视器，波特率 9600
 *   2. 修改下方 GESTURE_MODE，上传到板子
 *   3. 复制串口输出的所有数据，粘贴保存为对应 CSV 文件
 *
 * 采集模式：
 *   - GESTURE_MODE 0 = idle     （静止，每 2 秒自动采集）
 *   - GESTURE_MODE 1 = thrust   （前刺，1.7G 触发）
 *   - GESTURE_MODE 2 = circle   （画圈，1.7G 触发）
 *   - GESTURE_MODE 3 = levitate （上挑后下划，1.7G 触发）
 *
 * 动作说明：
 *   - idle    ：板子静置或自然手持不动
 *   - thrust  ：手腕发力向前刺出
 *   - circle  ：手腕顺/逆时针画一个完整圆圈
 *   - levitate：手腕向上挑一下，再往下划回来（像挑起再压下）
 *c:\Users\12758\cowork test\6125\Lumos_3_TestDeploy\Lumos_3_TestDeploy.ino
 * ⚠️ CSV 文件名必须是：idle.csv / thrust.csv / circle.csv / levitate.csv
 * ⚠️ 所有模式统一使用 1.7G 触发阈值，确保与部署代码一致
 */

#include <Arduino_LSM9DS1.h>

// ── 在这里修改采集模式（改完重新上传）────────────────────────
// 0 = idle      1 = thrust      2 = circle      3 = levitate
#define GESTURE_MODE 3
// ─────────────────────────────────────────────────────────────

// ── 统一触发阈值（所有动作模式均使用此值，与部署代码一致）───
const float MOTION_THRESHOLD = 1.7;   // G，|aX|+|aY|+|aZ|

// ── 采样配置 ──────────────────────────────────────────────────
const int NUM_SAMPLES      = 80;    // 每次采集样本数（约 0.67 秒 @ 119Hz）
const int IDLE_INTERVAL_MS = 2000;  // idle 模式：自动采集间隔（毫秒）
// ─────────────────────────────────────────────────────────────

int samplesRead = NUM_SAMPLES;

void setup() {
  Serial.begin(9600);
  while (!Serial);

  if (!IMU.begin()) {
    Serial.println("Failed to initialize IMU!");
    while (1);
  }

  // CSV 表头（复制数据时一并包含）
  Serial.println("aX,aY,aZ,gX,gY,gZ");

  const char* mode_names[] = { "IDLE", "THRUST", "CIRCLE", "LEVITATE" };
  const char* mode_hints[] = {
    "auto capture every 2s - keep board STILL",
    "do a forward thrust when ready",
    "draw a full circle when ready",
    "flick UP then sweep DOWN when ready"
  };
  Serial.print("# MODE: ");
  Serial.print(mode_names[GESTURE_MODE]);
  Serial.print(" - threshold=");
  if (GESTURE_MODE == 0) {
    Serial.println("N/A (timed)");
  } else {
    Serial.print(MOTION_THRESHOLD);
    Serial.println("G");
  }
  Serial.print("# HINT: ");
  Serial.println(mode_hints[GESTURE_MODE]);
}

void loop() {
  float aX, aY, aZ, gX, gY, gZ;

  if (GESTURE_MODE == 0) {
    // ── Mode 0: idle — 定时采集 ──────────────────────────────
    delay(IDLE_INTERVAL_MS);
    samplesRead = 0;

  } else {
    // ── Mode 1 / 2 / 3: 等待动作触发 ────────────────────────
    while (samplesRead == NUM_SAMPLES) {
      if (IMU.accelerationAvailable()) {
        IMU.readAcceleration(aX, aY, aZ);
        if (fabs(aX) + fabs(aY) + fabs(aZ) >= MOTION_THRESHOLD) {
          samplesRead = 0;
          break;
        }
      }
    }
  }

  // ── 采集 NUM_SAMPLES 个样本并输出 CSV ────────────────────
  while (samplesRead < NUM_SAMPLES) {
    if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
      IMU.readAcceleration(aX, aY, aZ);
      IMU.readGyroscope(gX, gY, gZ);

      samplesRead++;

      Serial.print(aX, 3); Serial.print(',');
      Serial.print(aY, 3); Serial.print(',');
      Serial.print(aZ, 3); Serial.print(',');
      Serial.print(gX, 3); Serial.print(',');
      Serial.print(gY, 3); Serial.print(',');
      Serial.print(gZ, 3);
      Serial.println();

      if (samplesRead == NUM_SAMPLES) {
        Serial.println();  // 空行分隔每次采集
      }
    }
  }
}
