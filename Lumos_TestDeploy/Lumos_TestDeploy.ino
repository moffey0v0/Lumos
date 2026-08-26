/*
 * Lumos_6_TestDeploy_TFLMicro.ino
 * =================================
 * 【方案一：换库版本】官方 tflite-micro-arduino-examples 库
 * 相比 Harvard_TinyMLx 版本的改动：
 *   - 删除 #include <tensorflow/lite/micro/micro_error_reporter.h>
 *   - 删除 tflite::MicroErrorReporter globalErrorReporter
 *   - MicroInterpreter 构造函数去掉 &globalErrorReporter 参数
 *   新库支持 EXPAND_DIMS v1 / Conv1D+BN int8，模型架构无需修改
 *
 * 库安装：Arduino Library Manager 搜索 "Arduino_TensorFlowLite" 安装最新版
 *        或从 https://github.com/tensorflow/tflite-micro-arduino-examples 下载 ZIP
 *
 * 【升级版测试文件 v6】双独立 Arena + Placement New + NVIC TDM
 * 无 BLE，保留全部诊断输出，用于验证新模型后再切到 Lumos_6_Deploy_TFLMicro
 *
 * Arena 大小：
 *   gestureArenaSize  20KB（手势模型 V2，实际约13KB）
 *   kwsArenaSize      70KB（KWS float32，实际约62KB）
 *   总 Arena          90KB
 *
 * 配套模型：
 *   gesture_model.h  ← Lumos_Gesture_V2_Training.ipynb 生成
 *   kws_model.h      ← kws_v2_train/Lumos_KWS_Training.ipynb 生成
 *
 * 测试流程：
 *   1. 先跑 Lumos_6_TestDeploy 观察 Serial 输出，确认两个 Arena 用量正常
 *   2. 确认手势和语音识别准确后，再烧 Lumos_6_Deploy（精简输出版）
 *
 * 切换模式（改注释即可）：
 *   双模默认：  #define KWS_ENABLED            ← 当前
 *   单测手势：  注释掉 #define KWS_ENABLED
 *   单测语音：  保留 KWS_ENABLED，取消注释 #define KWS_ONLY_TEST
 */

#include <new>
#include <Arduino_LSM9DS1.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "gesture_model.h"
#include "kws_model.h"
#include "cmsis_os2.h"

// ══════════════════════════════════════════════════════════════
// HardFault 诊断（完整版，带寄存器位域解码）
// ══════════════════════════════════════════════════════════════
extern "C" void mbed_die(void) {
  digitalWrite(LEDG, HIGH); digitalWrite(LEDB, HIGH); digitalWrite(LEDR, LOW);

  Serial.println("\n\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
  Serial.println("!!! SYSTEM CRASH — mbed_die  !!!");
  Serial.println("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");

  uint32_t cfsr = SCB->CFSR;
  uint32_t hfsr = SCB->HFSR;
  uint32_t msp_v, psp_v;
  asm volatile("mrs %0, msp" : "=r"(msp_v));
  asm volatile("mrs %0, psp" : "=r"(psp_v));

  Serial.print("[FAULT] CFSR = 0x"); Serial.println(cfsr, HEX);
  Serial.print("[FAULT] HFSR = 0x"); Serial.println(hfsr, HEX);
  Serial.print("[FAULT] MSP  = 0x"); Serial.println(msp_v, HEX);
  Serial.print("[FAULT] PSP  = 0x"); Serial.println(psp_v, HEX);

  if (hfsr & (1UL << 30)) Serial.println("[FAULT] HFSR.FORCED  → 由低级 fault 强制升级为 HardFault");
  if (hfsr & (1UL <<  1)) Serial.println("[FAULT] HFSR.VECTBL  → 取向量表时总线错误");
  if (cfsr & (1<<4))  Serial.println("[FAULT] MSTKERR   → 入栈时 MemManage Fault（栈越界）");
  if (cfsr & (1<<3))  Serial.println("[FAULT] MUNSTKERR → 出栈时 MemManage Fault");
  if (cfsr & (1<<1))  Serial.println("[FAULT] DACCVIOL  → 数据访问违规");
  if (cfsr & (1<<0))  Serial.println("[FAULT] IACCVIOL  → 指令访问违规（PC 跑飞）");
  if (cfsr & (1<<7))  { Serial.print("[FAULT] MMARVALID → 违规地址 MMFAR = 0x"); Serial.println(SCB->MMFAR, HEX); }
  if (cfsr & (1<<12)) Serial.println("[FAULT] STKERR    → 入栈时总线错误（栈溢出）");
  if (cfsr & (1<<11)) Serial.println("[FAULT] UNSTKERR  → 出栈时总线错误");
  if (cfsr & (1<<9))  Serial.println("[FAULT] PRECISERR → 精确总线错误");
  if (cfsr & (1<<8))  Serial.println("[FAULT] IBUSERR   → 指令总线错误");
  if (cfsr & (1<<15)) { Serial.print("[FAULT] BFARVALID → 总线错误地址 BFAR = 0x"); Serial.println(SCB->BFAR, HEX); }
  if (cfsr & (1<<25)) Serial.println("[FAULT] DIVBYZERO → 整数除以零");
  if (cfsr & (1<<24)) Serial.println("[FAULT] UNALIGNED → 非对齐内存访问");
  if (cfsr & (1<<19)) Serial.println("[FAULT] NOCP      → 访问未启用的协处理器");
  if (cfsr & (1<<18)) Serial.println("[FAULT] INVPC     → 无效 EXC_RETURN");
  if (cfsr & (1<<17)) Serial.println("[FAULT] INVSTATE  → EPSR.T/IT 位非法");
  if (cfsr & (1<<16)) Serial.println("[FAULT] UNDEFINSTR→ 未定义指令");

  Serial.flush();
  delay(500);
  while (1) {
    digitalWrite(LEDR, LOW);  delay(300);
    digitalWrite(LEDR, HIGH); delay(300);
  }
}

#define KWS_ENABLED
// #define KWS_ONLY_TEST

// ★ Per-feature CMN 启用：训练 extract_mfcc 同步加入相同归一化
// 对每个 MFCC 系数，在 49 帧内做 z-score（均值归零，除以标准差）
// 作用：消除麦克风频率响应差异 + AGC 幅度变化 → 解决 domain gap
// 训练与部署必须一致：两端都做 CMN（#define KWS_DISABLE_CMN 已移除）
// #define KWS_DISABLE_CMN

#ifdef KWS_ENABLED
#include <PDM.h>
#endif

// ── 参数配置 ──────────────────────────────────────────────────
const float MOTION_THRESHOLD = 2.5;
// L1 加速度门槛（|aX|+|aY|+|aZ|）：
// 静止时重力的 L1 最大值 = sqrt(3) ≈ 1.73g（45° 斜放时）
// 1.7 几乎等于纯重力上限，轻微晃动就触发 → 改为 2.5
// 2.5 要求额外 ~0.75g 以上的运动加速度才触发，对应真实挥杆动作
const int   NUM_SAMPLES      = 80;
const float IDLE_STD_THRESH  = 0.15;

const char* GESTURES[] = { "circle", "idle", "levitate", "thrust" };
#define NUM_GESTURES 4
const float GESTURE_THRESH[NUM_GESTURES] = { 0.40, 0.40, 0.35, 0.55 };

const unsigned long GESTURE_COOLDOWN_MS = 1500;
static unsigned long last_trigger_ms    = 0;

// ══════════════════════════════════════════════════════════════
// TFLite 双独立 Arena
//
// Arena 尺寸（相对原始版本已多次调整，以下为当前值）：
//   gestureArenaSize  20KB
//   kwsArenaSize      70KB  （int8 权重/float32 I/O 模型，实测约需 62KB）
//
// 首次运行后观察 Serial "[MEM] Arena 已用" 两行输出：
//   若 gesture < 16KB → 可缩小到 16KB，把差额加给 kws
//   若 kws < 40KB     → 可缩小到 45KB
// ══════════════════════════════════════════════════════════════
static tflite::AllOpsResolver     globalOpsResolver;

constexpr int gestureArenaSize = 20 * 1024;   // ← V2 改动（原 8KB）
byte gestureArena[gestureArenaSize] __attribute__((aligned(16)));

#ifdef KWS_ENABLED
constexpr int kwsArenaSize = 70 * 1024;       // int8权重/float32 I/O 模型约需62KB，70KB留余量
byte kwsArena[kwsArenaSize] __attribute__((aligned(16)));
#endif

const tflite::Model* tflModel = nullptr;
const tflite::Model* kwsModel = nullptr;

static uint8_t gesture_interp_buf[sizeof(tflite::MicroInterpreter)] __attribute__((aligned(16)));

void led_set(bool r, bool g, bool b);
void led_flash(bool r, bool g, bool b, int n, int on_ms = 150, int off_ms = 100);

// ══════════════════════════════════════════════════════════════
// KWS 模块
// ══════════════════════════════════════════════════════════════
#ifdef KWS_ENABLED

// 阈值 + margin 双重过滤（CMN 启用后模型置信度大幅提升，对应提高阈值）
// 实测真实触发：lumos 0.85-0.97，wingardium 0.78-0.85
// 阈值贴近真实触发下沿，留出余量过滤 false positive
const float KWS_THRESH_LUMOS      = 0.73f;   // 0.80→0.73：捕捉 0.74-0.79 范围的真实触发
const float KWS_THRESH_WINGARDIUM = 0.72f;
const float KWS_MARGIN_LUMOS      = 0.50f;   // lumos - noise 必须 > 此值
const float KWS_MARGIN_WINGARDIUM = 0.45f;   // wingardium - noise 必须 > 此值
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
// gestureArena 借给 mfcc_re/mfcc_im（KWS 期间 gestureArena 闲置）
// 现为 20KB，mfcc_re(2KB)+mfcc_im(2KB)=4KB < 20KB ✓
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
  Serial.println("[MFCC] 查找表初始化完成");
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
    int half   = len >> 1;
    int stride = N / len;
    for (int i = 0; i < N; i += len) {
      for (int j = 0; j < half; j++) {
        int   tw = j * stride;
        float ur = re[i+j+half] * mfcc_twiddle_re[tw] - im[i+j+half] * mfcc_twiddle_im[tw];
        float ui = re[i+j+half] * mfcc_twiddle_im[tw] + im[i+j+half] * mfcc_twiddle_re[tw];
        re[i+j+half] = re[i+j] - ur;
        im[i+j+half] = im[i+j] - ui;
        re[i+j]     += ur;
        im[i+j]     += ui;
      }
    }
  }
}

// audio_offset：窗口时间偏移（采样点数），用于多窗口扫描
// 偏移 N 等价于把 MFCC 窗口向后推 N/16000 秒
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
      float lo  = mfcc_mel_bins[m];
      float ctr = mfcc_mel_bins[m + 1];
      float hi  = mfcc_mel_bins[m + 2];
      int lo_bin = max(0,               (int)ceilf(lo));
      int hi_bin = min(MFCC_N_BINS - 1, (int)floorf(hi));
      float energy = 0.0f;
      for (int k = lo_bin; k <= hi_bin; k++) {
        float pwr = mfcc_re[k]*mfcc_re[k] + mfcc_im[k]*mfcc_im[k];
        float w;
        if ((float)k <= ctr) {
          float d = ctr - lo; w = (d < 1e-8f) ? 0.0f : ((float)k - lo) / d;
        } else {
          float d = hi - ctr; w = (d < 1e-8f) ? 0.0f : (hi - (float)k) / d;
        }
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
  // ★ Per-feature CMN（z-score：每个 MFCC 系数在 49 帧内归一化）
  // 消除麦克风频率响应差异 + AGC 幅度变化（domain gap 核心修复）
  // 训练侧 extract_mfcc 做了相同操作 → 两端对齐
#ifndef KWS_DISABLE_CMN
  for (int k = 0; k < MFCC_N_COEF; k++) {
    float mean = 0.0f;
    for (int f = 0; f < MFCC_FRAMES; f++) mean += inp->data.f[f * MFCC_N_COEF + k];
    mean /= MFCC_FRAMES;
    float var = 0.0f;
    for (int f = 0; f < MFCC_FRAMES; f++) {
      float d = inp->data.f[f * MFCC_N_COEF + k] - mean; var += d * d;
    }
    float std = sqrtf(var / MFCC_FRAMES + 1e-8f);
    for (int f = 0; f < MFCC_FRAMES; f++)
      inp->data.f[f * MFCC_N_COEF + k] = (inp->data.f[f * MFCC_N_COEF + k] - mean) / std;
  }
#endif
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
    Serial.print("[MEM] KWS Arena 已用: ");
    Serial.print(kwsInterpreter->arena_used_bytes());
    Serial.print(" / "); Serial.print(kwsArenaSize); Serial.println(" bytes");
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

  Serial.print("[KWS] 声音能量="); Serial.print(avg_energy);
  Serial.print("，峰值="); Serial.print(peak);
  Serial.print("，AGC倍数="); Serial.print(agc_gain, 1);
  Serial.println("，计算 MFCC...");

  compute_mfcc(audio_buffer, kwsInput, dc_offset, agc_gain);
  memmove(audio_buffer, audio_buffer + hop, hop * sizeof(int16_t));
  audio_collected = hop;

  if (kwsInterpreter->Invoke() != kTfLiteOk) {
    Serial.println("[KWS][ERROR] Invoke failed!");
    return;
  }

  float p_lumos      = kwsOutput->data.f[0];
  float p_noise      = kwsOutput->data.f[1];
  float p_wingardium = kwsOutput->data.f[2];

  Serial.print("[KWS] lumos="); Serial.print(p_lumos, 3);
  Serial.print("  noise=");     Serial.print(p_noise, 3);
  Serial.print("  wingardium=");Serial.println(p_wingardium, 3);

  unsigned long now = millis();

  bool lumos_ok = (p_lumos > KWS_THRESH_LUMOS) &&
                  ((p_lumos - p_noise) > KWS_MARGIN_LUMOS) &&
                  ((now - last_trigger_ms) > GESTURE_COOLDOWN_MS);
  bool wing_ok  = (p_wingardium > KWS_THRESH_WINGARDIUM) &&
                  ((p_wingardium - p_noise) > KWS_MARGIN_WINGARDIUM) &&
                  ((now - last_trigger_ms) > GESTURE_COOLDOWN_MS);

  if (lumos_ok) {
    Serial.print("[KWS] ✓ Lumos! ("); Serial.print(p_lumos, 2);
    Serial.print(", margin="); Serial.print(p_lumos - p_noise, 2); Serial.println(")");
    kws_last_detect_ms = now;
    last_trigger_ms    = now;
    led_flash(false, false, true, 3);
  } else if (wing_ok) {
    Serial.print("[KWS] ✓ Wingardium Leviosa! ("); Serial.print(p_wingardium, 2);
    Serial.print(", margin="); Serial.print(p_wingardium - p_noise, 2); Serial.println(")");
    kws_last_detect_ms = now;
    last_trigger_ms    = now;
    led_flash(false, true, false, 3);
  } else {
    const char* top = (p_lumos > p_wingardium && p_lumos > p_noise)
                      ? "lumos" : (p_wingardium > p_noise ? "wingardium" : "noise");
    Serial.print("[KWS] noise / 未通过（最高: "); Serial.print(top);
    if (p_lumos > p_wingardium && p_lumos > p_noise)
      { Serial.print(", margin="); Serial.print(p_lumos - p_noise, 2); }
    else if (p_wingardium > p_noise)
      { Serial.print(", margin="); Serial.print(p_wingardium - p_noise, 2); }
    Serial.println("）");
  }

  led_set(true, true, true);
  Serial.println("─────────────────────────────────────");
}

#endif  // KWS_ENABLED

// ── LED（active LOW）──────────────────────────────────────────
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

// ══════════════════════════════════════════════════════════════
// 手势采集 + 推理（保留完整诊断）
// ══════════════════════════════════════════════════════════════
void handle_gesture() {
  led_set(false, false, false);
  Serial.println("[DETECT] 动作触发，采集中...");

  tflite::MicroInterpreter* gInterp =
    new(gesture_interp_buf) tflite::MicroInterpreter(
        tflModel, globalOpsResolver, gestureArena, gestureArenaSize);

  if (gInterp->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] Gesture AllocateTensors failed!");
    gInterp->~MicroInterpreter();
    led_flash(true, false, false, 3);
    return;
  }

  // ── Arena 用量诊断 ────────────────────────────────────────
  Serial.print("[MEM] Gesture Arena 已用: ");
  Serial.print(gInterp->arena_used_bytes());
  Serial.print(" / "); Serial.print(gestureArenaSize); Serial.println(" bytes");

  // ── MSP/PSP 寄存器快照 ───────────────────────────────────
  {
    uint32_t msp_v, psp_v;
    asm volatile("mrs %0, msp" : "=r"(msp_v));
    asm volatile("mrs %0, psp" : "=r"(psp_v));
    Serial.print("[MEM] MSP=0x"); Serial.print(msp_v, HEX);
    Serial.print("  PSP=0x"); Serial.println(psp_v, HEX);
  }

  // ── CMSIS-RTOS2 线程栈高水位 ─────────────────────────────
  {
    osThreadId_t tid    = osThreadGetId();
    uint32_t stack_sz   = osThreadGetStackSize(tid);
    uint32_t stack_free = osThreadGetStackSpace(tid);
    Serial.print("[MEM] 线程栈 总="); Serial.print(stack_sz);
    Serial.print("B 已用="); Serial.print(stack_sz - stack_free);
    Serial.print("B 剩余="); Serial.print(stack_free); Serial.println("B");
    if (stack_free < 1024) Serial.println("[WARN] ⚠ PSP 剩余 <1KB！");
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
      input->data.f[samples*6+0] = (aX + 4.0f) / 8.0f;
      input->data.f[samples*6+1] = (aY + 4.0f) / 8.0f;
      input->data.f[samples*6+2] = (aZ + 4.0f) / 8.0f;
      input->data.f[samples*6+3] = (gX + 2000.0f) / 4000.0f;
      input->data.f[samples*6+4] = (gY + 2000.0f) / 4000.0f;
      input->data.f[samples*6+5] = (gZ + 2000.0f) / 4000.0f;
      float mag = sqrtf(aX*aX + aY*aY + aZ*aZ);
      samples++;
      float delta = mag - mag_mean;
      mag_mean   += delta / samples;
      mag_M2     += delta * (mag - mag_mean);
    } else {
      yield();
    }
  }

  float mag_std = sqrtf(mag_M2 / NUM_SAMPLES);
  Serial.print("[STD] 加速度幅度标准差 = "); Serial.println(mag_std, 3);

  if (mag_std < IDLE_STD_THRESH) {
    Serial.println("  → 运动幅度过小，判为 idle（跳过推理）");
    gInterp->~MicroInterpreter();
    led_flash(true, true, true, 1, 200);
    return;
  }

  Serial.println("[GESTURE] 推理中...");
  Serial.flush();
  delay(50);

  if (gInterp->Invoke() != kTfLiteOk) {
    Serial.println("[ERROR] Gesture Invoke failed!");
    gInterp->~MicroInterpreter();
    led_flash(true, false, false, 3);
    return;
  }
  Serial.println("[GESTURE] Invoke() ✓");

  int   best_idx  = 0;
  float best_prob = 0.0f;
  Serial.println("── 手势推理结果 ──────────────────");
  for (int i = 0; i < NUM_GESTURES; i++) {
    float prob = output->data.f[i];
    if (prob > best_prob) { best_prob = prob; best_idx = i; }
    Serial.print("  "); Serial.print(GESTURES[i]);
    Serial.print(": "); Serial.print(prob, 3);
    Serial.print("  |");
    for (int b = 0; b < (int)(prob * 20); b++) Serial.print("=");
    Serial.println();
  }

  const char* g = GESTURES[best_idx];
  if (best_prob >= GESTURE_THRESH[best_idx]) {
    Serial.print("  → ✓ "); Serial.print(g);
    Serial.print(" ("); Serial.print(best_prob, 2);
    Serial.print(") 门槛="); Serial.print(GESTURE_THRESH[best_idx], 2); Serial.println();
    if      (strcmp(g, "thrust")   == 0) led_flash(false, true,  false, 3);
    else if (strcmp(g, "circle")   == 0) led_flash(true,  false, false, 3);
    else if (strcmp(g, "levitate") == 0) led_flash(false, false, true,  3);
    else                                 led_flash(true,  true,  true,  1, 200);
  } else {
    Serial.print("  → 置信度不足 ("); Serial.print(best_prob, 2);
    Serial.print(" < 门槛="); Serial.print(GESTURE_THRESH[best_idx], 2); Serial.println(")，跳过");
    led_flash(true, true, true, 1, 200);
  }

  gInterp->~MicroInterpreter();
}

// ══════════════════════════════════════════════════════════════
// setup
// ══════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(9600);
  while (!Serial && millis() < 3000);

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
  // mfcc_re/mfcc_im 借用 gestureArena 前 4KB（KWS 期间 gestureArena 闲置）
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

  led_set(true, true, true);
  Serial.println("─────────────────────────────────────");
  Serial.println(">>> Lumos TestDeploy v6 (gesture 20KB + KWS 70KB) 就绪 <<<");
  Serial.println("─────────────────────────────────────");
}

// ══════════════════════════════════════════════════════════════
// loop（与 Lumos_3_TestDeploy 完全相同，仅 arena 大小不同）
// ══════════════════════════════════════════════════════════════
void loop() {

// ── KWS 专测模式 ──────────────────────────────────────────────
#if defined(KWS_ENABLED) && defined(KWS_ONLY_TEST)
  static unsigned long pdm_last_ready = 0;
  if (!audio_ready) {
    yield();
    if (pdm_last_ready > 0 && (millis() - pdm_last_ready > 2500)) {
      Serial.println("[KWS] ⚠ PDM 看门狗，重启...");
      PDM.end(); delay(20);
      audio_ready = false; audio_collected = 0;
      PDM.begin(1, SAMPLE_RATE);
      pdm_last_ready = millis();
    }
    return;
  }
  pdm_last_ready = millis();
  handle_kws();
  return;
#endif

// ── 正常模式：语音轮询 + IMU 门控手势 ────────────────────────
#ifdef KWS_ENABLED
  if (kwsInterpreter && audio_ready) {
    if (kws_warmup) {
      kws_warmup      = false;
      audio_ready     = false;
      audio_collected = 0;
      Serial.println("[KWS] 预热完成，开始监听");
    } else {
      handle_kws();
    }
  }
#endif

  if (!IMU.accelerationAvailable()) { yield(); return; }

  float aX, aY, aZ;
  IMU.readAcceleration(aX, aY, aZ);
  if (fabs(aX) + fabs(aY) + fabs(aZ) < MOTION_THRESHOLD) { yield(); return; }

  // ── 动作触发：停 PDM → 析构 KWS 解释器 → 手势推理 → 重建 KWS
#ifdef KWS_ENABLED
  if (kwsInterpreter) {
    NRF_PDM->TASKS_STOP = 1;
    NVIC_DisableIRQ(PDM_IRQn);
    NVIC_ClearPendingIRQ(PDM_IRQn);
    kwsInterpreter->~MicroInterpreter();
    kwsInterpreter = nullptr;
  }
#endif

  handle_gesture();

#ifdef KWS_ENABLED
  init_kws_interp();
  if (kwsInterpreter) {
    audio_ready     = false;
    audio_collected = 0;
    kws_warmup      = true;
    NVIC_ClearPendingIRQ(PDM_IRQn);
    NVIC_EnableIRQ(PDM_IRQn);
    NRF_PDM->TASKS_START = 1;
    Serial.println("[KWS] PDM 已唤醒，恢复语音监听");
  }
#endif

  Serial.println("─────────────────────────────────────");
  led_set(true, true, true);
}
