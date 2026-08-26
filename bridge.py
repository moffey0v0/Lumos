"""
bridge.py — Lumos 魔法棒 Python 桥接脚本 v2
=============================================
架构说明：
  Arduino 板上同时运行手势 + KWS 两个模型（TDM 双模），
  识别成功后直接通过 BLE 发送结果字符串到本脚本，
  本脚本仅负责 BLE 接收 → HTTP 转发 → ESP8266 控制 LED。

  ⚠️ v2 不再做电脑端语音识别（Google Speech API 已移除），
     语音识别已在 Arduino 板上完成。

BLE 指令对照表（Arduino → bridge）：
  "LUMOS_ON"   → HTTP /on       → LED 渐亮（暖白色，常亮）
  "CIRCLE_OFF" → HTTP /off      → LED 缓缓熄灭（不论当前是白光还是蓝光）
  "LEVITATE"   → HTTP /levitate → 缓慢蓝光脉冲 ×3，结束后熄灭

依赖安装：
  pip install bleak requests

运行方式：
  python bridge.py

注意：
  - ESP_IP 必须与 ESP8266 串口监视器里显示的 IP 一致
  - Arduino 广播名 "Lumos-Wand" 必须与 Lumos_4_Deploy.ino 的 DEVICE_NAME 一致
  - 如果扫描不到设备：确认 Arduino 已上电且 BLE 已初始化（白灯亮）
"""
import asyncio
import requests
from bleak import BleakScanner, BleakClient

# ══════════════════════════════════════════════════════════════
# ★ 配置区 — 每次换网络环境时只需改这里
# ══════════════════════════════════════════════════════════════
ESP_IP      = "192.168.18.180"              # ← ESP8266 的 IP（看串口监视器）
CHAR_UUID   = "AB12CD35-1234-1234-1234-ABCDEF123456"
DEVICE_NAME = "Lumos-Wand"                  # 必须与 Deploy.ino 中 BLE.setLocalName 一致
HTTP_TIMEOUT = 2.0                          # HTTP 请求超时（秒）
# ══════════════════════════════════════════════════════════════


def send_http(endpoint: str, label: str = ""):
    """向 ESP8266 发送 HTTP GET 请求控制 LED"""
    try:
        url = f"http://{ESP_IP}{endpoint}"
        r = requests.get(url, timeout=HTTP_TIMEOUT)
        tag = f" [{label}]" if label else ""
        print(f"[HTTP]{tag} → {url}  ({r.status_code})")
    except requests.exceptions.ConnectionError:
        print(f"[HTTP] ✗ 无法连接 {ESP_IP}，请检查 ESP8266 是否在线")
    except requests.exceptions.Timeout:
        print(f"[HTTP] ✗ 请求超时 ({HTTP_TIMEOUT}s)")
    except Exception as e:
        print(f"[HTTP] ✗ 请求失败: {e}")


def handle_command(cmd: str):
    """
    处理来自 Arduino 的 BLE 指令

    指令来源：
      - 手势推理结果（thrust / circle / levitate）
      - KWS 识别结果（Lumos / Wingardium）
    """
    print(f"\n[BLE RX] '{cmd}'")

    if cmd == "LUMOS_ON":
        # 来自：thrust 手势 OR KWS 识别到 "Lumos"
        print("[ACTION] ✨ Lumos！→ 开灯")
        send_http("/on", "LUMOS")

    elif cmd == "CIRCLE_OFF":
        # 来自：circle 手势（画圈关灯）
        print("[ACTION] 🌑 Nox！→ 关灯")
        send_http("/off", "NOX")

    elif cmd == "LEVITATE":
        # 来自：levitate 手势 OR KWS 识别到 "Wingardium Leviosa"
        # ESP8266 /levitate 端点：缓慢蓝光脉冲 ×3，结束后自动熄灭
        print("[ACTION] 🪄 Wingardium Leviosa！→ 蓝光脉冲")
        send_http("/levitate", "LEVITATE")

    else:
        print(f"[WARN] 未知指令 '{cmd}'，已忽略")


def notification_handler(sender, data: bytearray):
    """BLE 通知回调（由 bleak 异步触发）"""
    cmd = data.decode("utf-8").strip()
    handle_command(cmd)


async def connect_and_listen():
    """扫描 Arduino BLE 设备并持续监听通知"""
    print(f"[BLE] 扫描设备 '{DEVICE_NAME}'...")

    device = None
    while device is None:
        devices = await BleakScanner.discover(timeout=5.0)
        for d in devices:
            if d.name == DEVICE_NAME:
                device = d
                break
        if device is None:
            print("[BLE] 未找到设备，3 秒后重试...")
            print("      请确认 Arduino 已上电并初始化完成（白灯亮）")
            await asyncio.sleep(3)

    print(f"[BLE] 找到设备：{device.address}")

    async with BleakClient(device.address) as client:
        print("[BLE] ✓ 已连接！")
        print(f"[BLE] 监听特征 {CHAR_UUID}")
        print("="*50)
        print("  就绪！等待魔法棒指令...")
        print("  thrust 手势 / 喊 Lumos → 开灯")
        print("  circle 手势            → 关灯")
        print("  levitate 手势 / 喊 Wingardium → 漂浮")
        print("="*50)
        print("  按 Ctrl+C 退出\n")

        await client.start_notify(CHAR_UUID, notification_handler)

        try:
            while client.is_connected:
                await asyncio.sleep(0.3)
        except KeyboardInterrupt:
            pass
        finally:
            await client.stop_notify(CHAR_UUID)
            print("\n[BLE] 已断开连接")


async def main():
    """主入口：断线后自动重连"""
    print("=" * 50)
    print("  Lumos Bridge v2 — 板上 KWS + BLE → HTTP")
    print(f"  ESP8266 IP：{ESP_IP}")
    print(f"  BLE 设备名：{DEVICE_NAME}")
    print("=" * 50 + "\n")

    while True:
        try:
            await connect_and_listen()
        except KeyboardInterrupt:
            print("\n[Bridge] 退出")
            break
        except Exception as e:
            print(f"\n[BLE] 连接错误：{e}")
            print("[BLE] 5 秒后重新扫描...\n")
            await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
