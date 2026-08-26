/*
 * Lumos_6_Deploy_TFLMicro.ino
 * =============================
 * 【方案一：换库版本】官方 tflite-micro-arduino-examples 库
 * 相比 Harvard_TinyMLx 版本的改动：
 *   - 删除 #include <tensorflow/lite/micro/micro_error_reporter.h>
 *   - 删除 tflite::MicroErrorReporter globalErrorReporter
 *   - MicroInterpreter 构造函数去掉 &globalErrorReporter 参数
 *   新库支持 EXPAND_DIMS v1 / Conv1D+BN int8，模型架构无需修改
 *
 * 库安装：Arduino Library Manager 搜索 "Arduino_TensorFlowLite" 安装最新版
 *
 * 【升级版 v6-int8 精简输出】双独立 Arena + Placement New + NVIC TDM + BLE 发送
 *
 * 相比 Lumos_4_Deploy.ino 的改动：
 *   gestureArenaSize  8KB  →  20KB   （适配手势模型 V2，实测约13KB）
 *   kwsArenaSize     62KB  →  70KB   （KWS float32 模型，实测约62KB）
 *   总 Arena          70KB →  90KB
 *   Serial 输出精简：只打印触发结果、BLE TX 和错误，无逐帧/逐类噪音
 *
 * 配套模型文件（放在本文件夹）：
 *   gesture_model.h  ← 由 Lumos_6_Upgraded/gesture_v2_train/Lumos_Gesture_V2_Training.ipynb 生成
 *   kws_model.h      ← 由 kws_v2_train/Lumos_KWS_Training.ipynb 生成
 *
 * KWS 模型为 float32（无量化），手势模型为 int8，
 * Arduino 端 data.f 写法、compute_mfcc() 等代码无需修改。
 *
 * 板子 RGB LED 行为（active LOW）：
 *   正常待机 / idle / noise / 置信度不足 / 冷却中  →  全灭
 *   发出任何 BLE 指令（LUMOS_ON / CIRCLE_OFF / LEVITATE）→ 白光缓亮缓灭一次
 *   错误（AllocateTensors / Invoke 失败）            →  红灯快闪 3 次
 *   启动完成                                         →  白光缓亮缓灭一次
 *
 * BLE 指令对照：
 *   thrust 手势 / KWS "Lumos"      → "LUMOS_ON"
 *   circle 手势                    → "CIRCLE_OFF"
 *   levitate 手势 / KWS "Wgdm"    → "LEVITATE"
 */

#include <new>
#include <Arduino_LSM9DS1.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include <ArduinoBLE.h>

#include "gesture_model.h"
#include "kws_model.h"

// ══════════════════════════════════════════════════════════════
// HardFault 诊断
// ══════════════════════════════════════════════════════════════
extern "C" void mbed_die(void) {
  digitalWrite(LEDG, HIGH); digitalWrite(LEDB, HIGH); digitalWrite(LEDR, LOW);
  Serial.println("\n[FAULT] SYSTEM CRASH — mbed_die");
  uint32_t cfsr = SCB->CFSR, hfsr = SCB->HFSR, msp_v, psp_v;
  asm volatile("mrs %0, msp" : "=r"(msp_v));
  asm volatile("mrs %0, psp" : "=r"(psp_v));
  Serial.print("[FAULT] CFSR=0x"); Serial.print(cfsr, HEX);
  Serial.print("  HFSR=0x"); Serial.print(hfsr, HEX);
  Serial.print("  MSP=0x"); Serial.print(msp_v, HEX);
  Serial.print("  PSP=0x"); Serial.println(psp_v, HEX);
  if (hfsr & (1UL<<30)) Serial.println("  HFSR.FORCED");
  if (cfsr & (1<<4))    Serial.println("  MSTKERR");
  if (cfsr & (1<<1))    Serial.println("  DACCVIOL");
  if (cfsr & (1<<0))    Serial.println("  IACCVIOL");
  Serial.flush(); delay(500);
  while (1) { digitalWrite(LEDR, LOW); delay(300); digitalWrite(LEDR, HIGH); delay(300); }
}

// ══════════════════════════════════════════════════════════════
// 模式开关
// ══════════════════════════════════════════════════════════════
#define KWS_ENABLED
// ★ Per-feature CMN 启用：训练 extract_mfcc 同步加入相同归一化
// 对每个 MFCC 系数，在 49 帧内做 z-score，消除麦克风频率响应差异 + AGC 幅度变化
// 训练与部署必须一致：两端都做 CMN（#define KWS_DISABLE_CMN 已移除）
// #define KWS_DISABLE_CMN

#ifdef KWS_ENABLED
#include <PDM.h>
#endif

// ══════════════════════════════════════════════════════════════
// BLE
// ══════════════════════════════════════════════════════════════
#define SERVICE_UUID  "AB12CD34-1234-1234-1234-ABCDEF123456"
#define CHAR_UUID     "AB12CD35-1234-1234-1234-ABCDEF123456"
#define DEVICE_NAME   "Lumos-Wand"

BLEService              wandService(SERVICE_UUID);
BLEStringCharacteristic wandChar(CHAR_UUID, BLERead | BLENotify, 32);

void send_ble(const char* msg) {
  if (BLE.connected()) {
    wandChar.writeValue(msg);
    Serial.print("[BLE TX] "); Serial.println(msg);
  } else {
    Serial.print("[BLE] 未连接，跳过: "); Serial.println(msg);
  }
}

// ══════════════════════════════════════════════════════════════
// 手势参数
// ══════════════════════════════════════════════════════════════
const float MOTION_THRESHOLD = 2.5;
const int   NUM_SAMPLES      = 80;
const float IDLE_STD_THRESH  = 0.15;

const char* GESTURES[] = { "circle", "idle", "levitate", "thrust" };
#define NUM_GESTURES 4
const float GESTURE_THRESH[NUM_GESTURES] = { 0.40, 0.40, 0.35, 0.55 };

const unsigned long GESTURE_COOLDOWN_MS = 1500;
static unsigned long last_trigger_ms = 0;

// ══════════════════════════════════════════════════════════════
// TFLite 双独立 Arena
//
// ★ V2 改动（仅此两行）：
//   gestureArenaSize  8KB → 20KB  适配 Conv1D×3 int8 模型（实测约 12-16KB）
//   kwsArenaSize     62KB → 70KB  适配 KWS float32 模型（实测约 62KB）
//   总 Arena 90KB
//
// 首次烧录后查看 Serial "[MEM] Arena 已用" 输出：
//   若 gesture Arena 使用量接近 20KB，可调大到 24KB（同时把 kws 减少 4KB）
// ══════════════════════════════════════════════════════════════
static tflite::AllOpsResolver     globalOpsResolver;

constexpr int gestureArenaSize = 20 * 1024;   // ← V2 改动（原 8KB）
byte gestureArena[gestureArenaSize] __attribute__((aligned(16)));

#ifdef KWS_ENABLED
constexpr int kwsArenaSize = 70 * 1024;       // float32 KWS 约需 62KB，70KB 留余量
byte kwsArena[kwsArenaSize] __attribute__((aligned(16)));
#endif

const tflite::Model* tflModel = nullptr;
const tflite::Model* kwsModel = nullptr;

static uint8_t gesture_interp_buf[sizeof(tflite::MicroInterpreter)] __attribute__((aligned(16)));

// ── 前向声明 ─────────────────────────────────────────────────
void led_set(bool r, bool g, bool b);
void led_flash(bool r, bool g, bool b, int n, int on_ms = 80, int off_ms = 60);
void led_fade_white();

// ══════════════════════════════════════════════════════════════
// KWS 模块（CMN 启用 + 阈值双重过滤，已与 Lumos_4_Deploy 有差异）
// ══════════════════════════════════════════════════════════════
#ifdef KWS_ENABLED

// 阈值 + margin 双重过滤（两个词分别设置，渐进调整）
const float KWS_THRESH_LUMOS      = 0.73f;
const float KWS_THRESH_WINGARDIUM = 0.72f;
const float KWS_MARGIN_LUMOS      = 0.50f;
const float KWS_MARGIN_WINGARDIUM = 0.45f;
#define KWS_COOLDOWN_MS 1500

static uint8_t kws_interp_buf[sizeof(tflite::MicroInterpreter)] __attribute__((aligned(16)));

tflite::MicroInterpreter* kwsInterpreter = nullptr;
TfLiteTensor*             kwsInput       = nullptr;
TfLiteTensor*             kwsOutput      = nullptr;

#define SAMPLE_RATE   16000
#define AUDIO_SAMPLES 16000
static int16_t       audio_buffer[AUDIO_SAMPLES];
static volatile int  audio_collected = 0;
static volatile bool audio_ready     = false;
static int16_t       pdm_drain[256];
static volatile bool kws_warmup = true;

void onPDMdata() {
  int available = PDM.available();
  if (available <= 0) return;
  int space = AUDIO_SAMPLES - audio_collected;
  if (!audio_ready && space > 0) {
    int samples  = available / 2;
    int to_store = (samples < space) ? samples : space;
    PDM.read(audio_buffer + audio_collected, to_store * 2);
    audio_collected += to_store;
    available -= to_store * 2;
    if (audio_collected >= AUDIO_SAMPLES) audio_ready = true;
  }
  while (available > 0) {
    int n = min(available, (int)sizeof(pdm_drain));
    int bytesRead = PDM.read(pdm_drain, n);
    if (bytesRead <= 0) break;
    available -= bytesRead;
  }
}

#define MFCC_N_FFT   512
#define MFCC_N_BINS  257
#define MFCC_N_MELS  128
#define MFCC_N_COEF  13
#define MFCC_FRAMES  49
#define MFCC_HOP     330

static float mfcc_hann[MFCC_N_FFT];
static float mfcc_twiddle_re[MFCC_N_FFT / 2];
static float mfcc_twiddle_im[MFCC_N_FFT / 2];
static float mfcc_mel_bins[MFCC_N_MELS + 2];
static float mfcc_dct[MFCC_N_COEF][MFCC_N_MELS];
static float mfcc_logmel[MFCC_N_MELS];
// mfcc_re/mfcc_im 借用 gestureArena 前 4KB（KWS 期间 gestureArena 闲置）
// gestureArena 现为 20KB，mfcc_re(2KB)+mfcc_im(2KB)=4KB < 20KB ✓
static float* mfcc_re = nullptr;
static float* mfcc_im = nullptr;

void mfcc_init_tables() {
  for (int i = 0; i < MFCC_N_FFT; i++)
    mfcc_hann[i] = 0.5f * (1.0f - cosf(TWO_PI * i / (MFCC_N_FFT - 1)));
  for (int k = 0; k < MFCC_N_FFT / 2; k++) {
    float angle = -TWO_PI * k / MFCC_N_FFT;
    mfcc_twiddle_re[k] = cosf(angle);
    mfcc_twiddle_im[k] = sinf(angle);
  }
  float mel_max = 2595.0f * log10f(1.0f + 8000.0f / 700.0f);
  for (int i = 0; i < MFCC_N_MELS + 2; i++) {
    float mel = (float)i / (MFCC_N_MELS + 1) * mel_max;
    float hz  = 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
    mfcc_mel_bins[i] = floorf((float)(MFCC_N_FFT + 1) * hz / (float)SAMPLE_RATE);
  }
  float s0 = 1.0f / sqrtf((float)MFCC_N_MELS);
  float sk = sqrtf(2.0f / (float)MFCC_N_MELS);
  for (int k = 0; k < MFCC_N_COEF; k++) {
    float scale = (k == 0) ? s0 : sk;
    for (int n = 0; n < MFCC_N_MELS; n++)
      mfcc_dct[k][n] = scale * cosf(PI * k * (2.0f * n + 1.0f) / (2.0f * MFCC_N_MELS));
  }
}

static void fft512(float* re, float* im) {
  const int N = MFCC_N_FFT;
  for (int i = 1, j = 0; i < N; i++) {
    int bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (int len = 2; len <= N; len <<= 1) {
    int half = len >> 1, stride = N / len;
    for (int i = 0; i < N; i += len) {
      for (int j = 0; j < half; j++) {
        int   tw = j * stride;
        float ur = re[i+j+half]*mfcc_twiddle_re[tw] - im[i+j+half]*mfcc_twiddle_im[tw];
        float ui = re[i+j+half]*mfcc_twiddle_im[tw] + im[i+j+half]*mfcc_twiddle_re[tw];
        re[i+j+half] = re[i+j] - ur;  im[i+j+half] = im[i+j] - ui;
        re[i+j] += ur;                im[i+j] += ui;
      }
    }
  }
}

void compute_mfcc(const int16_t* audio, TfLiteTensor* inp, int dc_offset, float gain) {
  for (int frame = 0; frame < MFCC_FRAMES; frame++) {
    int start = frame * MFCC_HOP - MFCC_N_FFT / 2;
    for (int i = 0; i < MFCC_N_FFT; i++) {
      int idx = start + i;
      float s = 0.0f;
      if (idx >= 0 && idx < AUDIO_SAMPLES) {
        float val = ((float)audio[idx] - dc_offset) * gain;
        if (val >  32767.0f) val =  32767.0f;
        if (val < -32768.0f) val = -32768.0f;
        s = val / 32768.0f;
      }
      mfcc_re[i] = s * mfcc_hann[i];
      mfcc_im[i] = 0.0f;
    }
    fft512(mfcc_re, mfcc_im);
    for (int m = 0; m < MFCC_N_MELS; m++) {
      float lo = mfcc_mel_bins[m], ctr = mfcc_mel_bins[m+1], hi = mfcc_mel_bins[m+2];
      int lo_bin = max(0, (int)ceilf(lo)), hi_bin = min(MFCC_N_BINS-1, (int)floorf(hi));
      float energy = 0.0f;
      for (int k = lo_bin; k <= hi_bin; k++) {
        float pwr = mfcc_re[k]*mfcc_re[k] + mfcc_im[k]*mfcc_im[k];
        float w;
        if ((float)k <= ctr) { float d = ctr-lo; w = (d<1e-8f)?0.0f:((float)k-lo)/d; }
        else                  { float d = hi-ctr; w = (d<1e-8f)?0.0f:(hi-(float)k)/d; }
        energy += pwr * fmaxf(0.0f, w);
      }
      mfcc_logmel[m] = 10.0f * log10f(fmaxf(1e-10f, energy));
    }
    for (int k = 0; k < MFCC_N_COEF; k++) {
      float sum = 0.0f;
      for (int n = 0; n < MFCC_N_MELS; n++) sum += mfcc_logmel[n] * mfcc_dct[k][n];
      inp->data.f[frame * MFCC_N_COEF + k] = sum;
    }
  }
  for (int k = 0; k < MFCC_N_COEF; k++) {
    float mean = 0.0f;
    for (int f = 0; f < MFCC_FRAMES; f++) mean += inp->data.f[f*MFCC_N_COEF+k];
    mean /= MFCC_FRAMES;
    float var = 0.0f;
    for (int f = 0; f < MFCC_FRAMES; f++) {
      float d = inp->data.f[f*MFCC_N_COEF+k] - mean; var += d*d;
    }
    float std = sqrtf(var / MFCC_FRAMES + 1e-8f);
    for (int f = 0; f < MFCC_FRAMES; f++)
      inp->data.f[f*MFCC_N_COEF+k] = (inp->data.f[f*MFCC_N_COEF+k] - mean) / std;
  }
}

#define KWS_VAD_THRESHOLD 300
#define KWS_GAIN          20.0f
#define KWS_HOP_SAMPLES   (AUDIO_SAMPLES / 2)

void init_kws_interp() {
  kwsInterpreter = new(kws_interp_buf) tflite::MicroInterpreter(
      kwsModel, globalOpsResolver, kwsArena, kwsArenaSize);
  if (kwsInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] KWS AllocateTensors failed!");
    kwsInterpreter->~MicroInterpreter();
    kwsInterpreter = nullptr;
  } else {
    kwsInput  = kwsInterpreter->input(0);
    kwsOutput = kwsInterpreter->output(0);
  }
}

void handle_kws() {
  if (!audio_ready || !kwsInterpreter) return;
  audio_ready = false;

  const int hop = KWS_HOP_SAMPLES;
  static unsigned long kws_last_detect_ms = 0;

  if (kws_last_detect_ms > 0 && (millis() - kws_last_detect_ms < KWS_COOLDOWN_MS)) {
    memmove(audio_buffer, audio_buffer + hop, hop * sizeof(int16_t));
    audio_collected = hop;
    return;
  }

  long dc_sum = 0;
  for (int i = 0; i < AUDIO_SAMPLES; i++) dc_sum += audio_buffer[i];
  int dc_offset = (int)(dc_sum / AUDIO_SAMPLES);

  float prev_val = ((float)audio_buffer[0] - dc_offset) * KWS_GAIN;
  uint32_t vad_energy = (uint32_t)abs((int)prev_val);
  for (int i = 1; i < AUDIO_SAMPLES; i++) {
    float curr_val = ((float)audio_buffer[i] - dc_offset) * KWS_GAIN;
    float pre = curr_val - 0.97f * prev_val;
    vad_energy += (uint32_t)abs((int)pre);
    prev_val = curr_val;
  }
  int avg_energy = (int)(vad_energy / AUDIO_SAMPLES);

  if (avg_energy < KWS_VAD_THRESHOLD) {
    memmove(audio_buffer, audio_buffer + hop, hop * sizeof(int16_t));
    audio_collected = hop;
    return;
  }

  int16_t peak = 0;
  for (int i = 0; i < AUDIO_SAMPLES; i++) {
    int v = (int)audio_buffer[i] - dc_offset;
    if (v < 0) v = -v;
    if ((int16_t)v > peak) peak = (int16_t)v;
  }
  float agc_gain = (peak > 0) ? fminf(32767.0f / (float)peak, 30.0f) : KWS_GAIN;

  compute_mfcc(audio_buffer, kwsInput, dc_offset, agc_gain);
  memmove(audio_buffer, audio_buffer + hop, hop * sizeof(int16_t));
  audio_collected = hop;

  if (kwsInterpreter->Invoke() != kTfLiteOk) {
    Serial.println("[ERROR] KWS Invoke failed");
    return;
  }

  float p_lumos      = kwsOutput->data.f[0];
  float p_noise      = kwsOutput->data.f[1];
  float p_wingardium = kwsOutput->data.f[2];

  unsigned long now = millis();

  bool lumos_ok = (p_lumos > KWS_THRESH_LUMOS) &&
                  ((p_lumos - p_noise) > KWS_MARGIN_LUMOS) &&
                  ((now - last_trigger_ms) > GESTURE_COOLDOWN_MS);
  bool wing_ok  = (p_wingardium > KWS_THRESH_WINGARDIUM) &&
                  ((p_wingardium - p_noise) > KWS_MARGIN_WINGARDIUM) &&
                  ((now - last_trigger_ms) > GESTURE_COOLDOWN_MS);

  if (lumos_ok) {
    Serial.print("[KWS] ✓ Lumos! ("); Serial.print(p_lumos, 2); Serial.println(")");
    kws_last_detect_ms = now;
    last_trigger_ms    = now;
    send_ble("LUMOS_ON");
    led_fade_white();
  } else if (wing_ok) {
    Serial.print("[KWS] ✓ Wingardium! ("); Serial.print(p_wingardium, 2); Serial.println(")");
    kws_last_detect_ms = now;
    last_trigger_ms    = now;
    send_ble("LEVITATE");
    led_fade_white();
  }
}

#endif  // KWS_ENABLED

// ══════════════════════════════════════════════════════════════
// LED 函数（active LOW）
// ══════════════════════════════════════════════════════════════
void led_set(bool r, bool g, bool b) {
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

void led_flash(bool r, bool g, bool b, int n, int on_ms, int off_ms) {
  for (int i = 0; i < n; i++) {
    led_set(r, g, b);
    delay(on_ms);
    led_set(false, false, false);
    if (i < n - 1) delay(off_ms);
  }
}

void led_fade_white() {
  for (int v = 255; v >= 0; v -= 5) {
    analogWrite(LEDR, v); analogWrite(LEDG, v); analogWrite(LEDB, v);
    delay(10);
  }
  delay(80);
  for (int v = 0; v <= 255; v += 5) {
    analogWrite(LEDR, v); analogWrite(LEDG, v); analogWrite(LEDB, v);
    delay(10);
  }
  digitalWrite(LEDR, HIGH); digitalWrite(LEDG, HIGH); digitalWrite(LEDB, HIGH);
}

// ══════════════════════════════════════════════════════════════
// 手势采集 + 推理
// ══════════════════════════════════════════════════════════════
void handle_gesture() {
  led_set(false, false, false);

  tflite::MicroInterpreter* gInterp =
    new(gesture_interp_buf) tflite::MicroInterpreter(
        tflModel, globalOpsResolver, gestureArena, gestureArenaSize);

  if (gInterp->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] Gesture AllocateTensors failed");
    gInterp->~MicroInterpreter();
    led_flash(true, false, false, 3);
    return;
  }

  TfLiteTensor* input  = gInterp->input(0);
  TfLiteTensor* output = gInterp->output(0);

  int   samples  = 0;
  float mag_mean = 0.0f, mag_M2 = 0.0f;
  float aX, aY, aZ, gX, gY, gZ;

  while (samples < NUM_SAMPLES) {
    if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
      IMU.readAcceleration(aX, aY, aZ);
      IMU.readGyroscope(gX, gY, gZ);
      // (N, 80, 6) 与 (N, 480) 内存布局相同：samples*6+channel 偏移不变
      input->data.f[samples*6+0] = (aX + 4.0f) / 8.0f;
      input->data.f[samples*6+1] = (aY + 4.0f) / 8.0f;
      input->data.f[samples*6+2] = (aZ + 4.0f) / 8.0f;
      input->data.f[samples*6+3] = (gX + 2000.0f) / 4000.0f;
      input->data.f[samples*6+4] = (gY + 2000.0f) / 4000.0f;
      input->data.f[samples*6+5] = (gZ + 2000.0f) / 4000.0f;
      float mag = sqrtf(aX*aX + aY*aY + aZ*aZ);
      samples++;
      float delta = mag - mag_mean;
      mag_mean += delta / samples;
      mag_M2   += delta * (mag - mag_mean);
    } else {
      BLE.poll();
      yield();
    }
  }

  float mag_std = sqrtf(mag_M2 / NUM_SAMPLES);
  if (mag_std < IDLE_STD_THRESH) {
    gInterp->~MicroInterpreter();
    return;
  }

  Serial.flush();
  delay(50);

  if (gInterp->Invoke() != kTfLiteOk) {
    Serial.println("[ERROR] Gesture Invoke failed");
    gInterp->~MicroInterpreter();
    led_flash(true, false, false, 3);
    return;
  }

  int   best_idx  = 0;
  float best_prob = 0.0f;
  for (int i = 0; i < NUM_GESTURES; i++) {
    float prob = output->data.f[i];
    if (prob > best_prob) { best_prob = prob; best_idx = i; }
  }

  const char* g = GESTURES[best_idx];

  if (best_prob < GESTURE_THRESH[best_idx] ||
      (millis() - last_trigger_ms) < GESTURE_COOLDOWN_MS) {
    // 置信度不足或冷却中 → 静默忽略

  } else {
    Serial.print("[G] "); Serial.print(g);
    Serial.print(" "); Serial.println(best_prob, 2);
    last_trigger_ms = millis();

    if (strcmp(g, "thrust") == 0) {
      send_ble("LUMOS_ON");
      led_fade_white();
    } else if (strcmp(g, "circle") == 0) {
      send_ble("CIRCLE_OFF");
      led_fade_white();
    } else if (strcmp(g, "levitate") == 0) {
      send_ble("LEVITATE");
      led_fade_white();
    }
  }

  gInterp->~MicroInterpreter();
}

// ══════════════════════════════════════════════════════════════
// setup
// ══════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(9600);

  pinMode(LEDR, OUTPUT); pinMode(LEDG, OUTPUT); pinMode(LEDB, OUTPUT);
  led_set(false, false, false);

  if (!IMU.begin()) {
    Serial.println("[ERROR] IMU init failed!");
    led_flash(true, false, false, 10); while (1);
  }
  Serial.println("[INIT] IMU OK");

  tflModel = tflite::GetModel(gesture_model);
  if (tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] Gesture model schema mismatch!");
    led_flash(true, false, false, 10); while (1);
  }
  Serial.println("[INIT] Gesture Model OK");

#ifdef KWS_ENABLED
  // mfcc_re/mfcc_im 借用 gestureArena 前 4KB（gestureArena 现为 20KB，足够）
  mfcc_re = (float*)gestureArena;
  mfcc_im = (float*)gestureArena + MFCC_N_FFT;
  mfcc_init_tables();

  kwsModel = tflite::GetModel(kws_model);
  if (kwsModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] KWS model schema mismatch!");
    led_flash(true, false, false, 10); while (1);
  }

  init_kws_interp();

  if (kwsInterpreter) {
    PDM.onReceive(onPDMdata);
    if (!PDM.begin(1, SAMPLE_RATE)) {
      Serial.println("[ERROR] PDM init failed!");
      kwsInterpreter = nullptr;
    } else {
      Serial.println("[INIT] KWS Model & PDM OK");
    }
  }
#endif

  if (!BLE.begin()) {
    Serial.println("[ERROR] BLE init failed!");
    led_flash(true, false, false, 10); while (1);
  }
  BLE.setLocalName(DEVICE_NAME);
  BLE.setAdvertisedService(wandService);
  wandService.addCharacteristic(wandChar);
  BLE.addService(wandService);
  wandChar.writeValue("READY");
  BLE.advertise();
  Serial.print("[INIT] BLE 广播中，名称: "); Serial.println(DEVICE_NAME);

  led_fade_white();
  Serial.println("[READY] Lumos v6-int8");
}

// ══════════════════════════════════════════════════════════════
// loop
// ══════════════════════════════════════════════════════════════
void loop() {
  BLE.poll();

#ifdef KWS_ENABLED
  if (kwsInterpreter && audio_ready) {
    if (kws_warmup) {
      kws_warmup      = false;
      audio_ready     = false;
      audio_collected = 0;
    } else {
      handle_kws();
    }
  }
#endif

  if (!IMU.accelerationAvailable()) { yield(); return; }

  float aX, aY, aZ;
  IMU.readAcceleration(aX, aY, aZ);
  if (fabs(aX) + fabs(aY) + fabs(aZ) < MOTION_THRESHOLD) { yield(); return; }


#ifdef KWS_ENABLED
  if (kwsInterpreter) {
    // 停 PDM（寄存器级，物理阻断 ISR）
    NRF_PDM->TASKS_STOP = 1;
    NVIC_DisableIRQ(PDM_IRQn);
    NVIC_ClearPendingIRQ(PDM_IRQn);
    // 析构 KWS 解释器，释放 kwsArena
    kwsInterpreter->~MicroInterpreter();
    kwsInterpreter = nullptr;
  }
#endif

  handle_gesture();

#ifdef KWS_ENABLED
  // Placement New 重建 KWS 解释器
  init_kws_interp();
  if (kwsInterpreter) {
    audio_ready     = false;
    audio_collected = 0;
    kws_warmup      = true;
    NVIC_ClearPendingIRQ(PDM_IRQn);
    NVIC_EnableIRQ(PDM_IRQn);
    NRF_PDM->TASKS_START = 1;
  }
#endif
}
