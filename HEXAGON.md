# GigaAM Hexagon preview: OPPO Find X9 Ultra

This ARM64 Android fork (`dev.delliaf.gigaam.npu`) installs alongside the original. It does not modify the recorder, Android, or other apps. No root. Upstream app self-updates are disabled for the preview; in-app model downloads, VAD, timestamps, exports, and diarization remain.

1. Open **Модели → Проверить NPU**. This uses a small bundled Sigmoid model and counts actual QNN and CPU profile events. A CPU-only result is reported as a failure. The app supplies its own extracted library directory to the documented FastRPC search path. This establishes HTP availability, not GigaAM encoder compatibility.
2. Select **GigaAM v4 FP32 (CPU)** or **GigaAM v4 Hexagon (NPU)** and use the existing download button. Both choices share a ~959 MB model bundle. The app verifies the length and SHA-256 of every file as usual.
3. Transcribe the same file in both modes. Keep audio track, speaker separation and other settings identical. Compare text, timestamps, elapsed time, and device heat. An available NPU does not guarantee a transcription speedup.
4. For Android diagnostics: `adb logcat -s GigaAMHexagon`. A real encoder run must report `HTP verified`. Some unsupported operators may remain on CPU; a run with no QNN activity fails visibly rather than pretending to use the NPU.

The official GigaAM v4 RNN-T weights are exported without INT8 quantization; only the E2E head is exported. CPU uses FP32 graphs. The QNN/HTP configuration uses the same FP32 graph weights with the hardware floating-point backend (FP16 math), and the RNN-T advance/decode graph stays on CPU in FP32. Inputs are padded to the fixed HTP window while passing the original length. See `tools/export_hexagon_v4.py` and `tools/hexagon-models.json`. The original v4 INT8 mode remains available for comparison.

## Build and provenance

- App base: [dubr1k/GigaAMGUI at d2ae3a8](https://github.com/dubr1k/GigaAMGUI/tree/d2ae3a81641d84e54e3ba52184c3ea61ff22f90b).
- Model: [ai-sage/GigaAM-v4 rnnt revision 9fe3ebf](https://huggingface.co/ai-sage/GigaAM-v4/tree/9fe3ebf50c9e0cce5eed60d546938632238b6a96), MIT. Use a local copy of this revision; no remote-code checkout is needed beyond the pinned source file.
- Android dependencies: ORT 1.30.0, QNN EP 2.9.0, QAIRT 2.53.0, the versions documented together for the Qualcomm Android plugin.
- Build: JDK 21, API 36, Gradle 9.9.3, `cd android && ./gradlew :core:models:test :core:asr:test :app:assembleRelease`. The build expects the two upstream Android JNI libraries for ARM64. Rebuild them with the upstream native scripts, or extract them from the official [3.8.0 ARM64 APK](https://github.com/dubr1k/GigaAMGUI/releases/tag/v3.3.0) after verifying SHA‑256 `543bffde8b516b69ee01ce2f3f6cf63ea2db166aa2ba34c08f460f16d1a90107`. The upstream release has corresponding licenses and sources.
- CPU validation on C222: the official demo recording matched the exported FP32 graph and the 2240-frame padded mode token for token (83 tokens). This does **not** substitute for checking HTP precision, speed, or power on the phone.

## Diagnostics

In Models, open **Журнал / Diagnostics**, enable detailed capture, repeat the NPU probe and a transcription, then use **Поделиться ZIP**. Capture is off by default. The archive is generated locally and shared only via the Android share chooser. It includes a bounded app-stage journal (model download, file verification, session setup, audio format and length, VAD, windows, encoder/decode timing, speaker stages and errors), recent inference-runtime messages for this process when available, and raw ONNX Runtime per-operator profiles for the probe and first encoder inference of captured sessions. Later windows still have stage and timing events. The app does not intentionally collect recording names, audio, or recognized text. Review diagnostics before sharing; they contain technical device details, timings and app/model metadata.

## CPU / NPU benchmark

Open Models → **Бенчмарк CPU / NPU**, pick a recording up to 3 minutes, and select comparison or an individual sustained test. Both runs use one decoded PCM clip and identical E2E weights. Each backend creates its own session once and reuses it on warm passes. The report includes wall time, process CPU time, per-stage CPU and wall time, process PSS snapshots, battery sensor temperature and Android thermal status. Charge-counter energy is whole-phone and approximate, and not extrapolated if charging or too small to register. Soak mode repeats one backend for about two minutes after initialization; it stops at phase/window boundaries when Android reports severe throttling or battery temperature reaches 43 °C. For comparison, use the same conditions and let the phone cool between soak runs. No compiled-artifact disk caching is enabled.

The progress screen and notification show **Подготовка модели** with an indeterminate indicator before ASR progress starts. No speed or energy number is asserted until it is measured on the phone.

The last completed benchmark is saved locally, survives closing the dialog, and can be shared from the fixed TXT button. It is also included in an exported diagnostics ZIP. Only the most recent report is kept; no audio or transcript is included.

For system-level comparison, use [benchmark-perfetto.pbtxt](benchmark-perfetto.pbtxt)
with wireless ADB (battery test, no charger). Open the benchmark screen and
select a recording and sustained mode before starting the capture. Use the same
clip, approximately equal starting temperatures, brightness, and diarization
settings for both modes. Keep both TXT reports, one per run.

```sh
adb push benchmark-perfetto.pbtxt /data/local/tmp/gigaam-bench.pbtxt
adb shell perfetto --background-wait --txt -c /data/local/tmp/gigaam-bench.pbtxt -o /data/misc/perfetto-traces/gigaam-cpu.perfetto-trace
# Once perfetto starts, tap Run on the phone. Wait for 170 seconds before pulling.
adb pull /data/misc/perfetto-traces/gigaam-cpu.perfetto-trace .
# Repeat after cooling with the Hexagon mode and change the trace filename.
```

CPU scheduling gives per-core residency and separates this app's threads from
system work. GPU busy samples depend on KGSL exposing them; frequency alone is not utilization. If the device exposes power
rails or hardware energy counters, identify those by name before attributing
any power to a specific block. Battery current × voltage estimates whole-device
power; compare energy per processed audio minute as well as mean power.
System traces include other process names; keep them private.

Preview 6: choose one recording and press **Полная проверка**. The app runs
both backends, includes speaker separation if installed, and prepares one
private ZIP with the report, recent native logs and ORT profiles for this run.
Enable the optional root switch only if you want to try otherwise-restricted
system counters. The root helper is fixed and read-only; without root it tries
the same read-only sources under the app UID. Missing counters are reported as
unavailable. Battery power estimates are for the whole phone, unplugged.

Preview 7 adds **Тест быстрого старта CPU → Hexagon**. This is an experimental
ASR-only queue test, not the default recognizer: CPU processes the first window
while HTP prepares in parallel, and subsequent windows switch only after HTP
can really run them. The ZIP separates first text, readiness, successful
handover, queue completion, and backend cleanup. On short input the first file
can finish before HTP is ready. Both sessions may briefly coexist in memory.

Full diagnostics retain Android charging/status, current, voltage, charge and
energy values. The optional fixed read-only sampler includes battery sysfs
fields. A vendor-current scale is only estimated when the same discharging
gauge's charge counter supports it. App I/O counters are not flash wear.
Transcripts stay out by default; the explicit text opt-in puts up to the first
three per backend in the saved TXT and ZIP.

Full diagnostics include this hybrid queue after the isolated backends (unless thermal protection stopped the run), and available vendor DSP/HTP counters plus QNN first-encoder timings.
