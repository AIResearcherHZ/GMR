# Rebocap Lite

运行依赖：`numpy`、`mujoco`、`mink`。视频录制额外需要 `imageio[ffmpeg]`。

Rebocap 的 [官方 Python SDK](https://doc.rebocap.com/zh-Hans/docs/SDK/) 采集端仅支持 Windows x64 和 Linux x86-64。GMR Lite 通过 UDP 接收，不加载 SDK；macOS、Windows/Linux ARM 和其他架构是否能运行 GMR，取决于该平台是否具备 GMR 运行依赖。

在支持 SDK 的机器上启动转发，`--host` 填 GMR 机器的 IP；与 GMR 同机可填 `127.0.0.1`。`--sdk-host` 填运行 Rebocap 且已启用 WebSocket 输出的主机，同机可省略（默认端口 `7690`）。

```bash
uv run --no-sync python rebocap/rebocap_udp_forwarder.py --sdk-host REBOCAP_HOST --host GMR_IP --port 9010
```

在 GMR 项目根目录启动接收和重定向：

```bash
uv run --no-sync python rebocap/rebocap_live_to_robot_lite.py --robot semi_taks_lv1 --port 9010 --motion_fps 30 --rate_limit
```

无图形界面运行时增加 `--no-viewer`。参数 `--rotation-mode`、`--no-rest-offset`、`--record_video` 与原程序一致。

脚本自带 `template.txt` 和 IK 配置，LV1 MuJoCo 资源共用项目的 `assets/Semi_Taks_LV1`，不依赖 `libs/drivers/rebocap` 下的接收器、BVH 转换器或 GMR 的 PyTorch 保存模块。
