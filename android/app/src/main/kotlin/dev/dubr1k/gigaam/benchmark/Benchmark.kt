package dev.dubr1k.gigaam.benchmark

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import dev.dubr1k.gigaam.BuildConfig
import dev.dubr1k.gigaam.audio.AudioImport
import dev.dubr1k.gigaam.core.asr.TranscriptionListener
import dev.dubr1k.gigaam.core.models.ModelCatalog
import dev.dubr1k.gigaam.diagnostics.Diagnostics
import dev.dubr1k.gigaam.models.ModelStorage
import dev.dubr1k.gigaam.models.ModelStore
import dev.dubr1k.gigaam.transcription.JobModel
import dev.dubr1k.gigaam.transcription.TranscriptionEngine
import kotlinx.coroutines.CancellationException
import java.io.File
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

internal enum class BenchMode { COMPARE, SOAK_CPU, SOAK_NPU }

private data class Mark(val time: Long, val cpu: Long) {
    companion object { fun now() = Mark(SystemClock.elapsedRealtime(), Process.getElapsedCpuTime()) }
}
private data class Span(val wall: Long, val cpu: Long) {
    val cores get() = if (wall > 0) cpu.toDouble() / wall else 0.0
    fun render() = f(wall / 1000.0) + " s / " + f(cpu / 1000.0) + " CPU-s / " + f(cores) + " cores"
    operator fun plus(other: Span) = Span(wall + other.wall, cpu + other.cpu)
    companion object { fun from(start: Mark, end: Mark = Mark.now()) = Span(end.time - start.time, end.cpu - start.cpu) }
}
private fun f(n: Double) = String.format(Locale.ROOT, "%.2f", n)

private data class Sensor(
    val t: Long, val temp: Int?, val thermal: Int?, val charge: Int?, val voltage: Int?, val plugged: Boolean?,
) {
    val hot get() = (thermal ?: 0) >= 3 || (temp ?: 0) >= 430
}
private class HeatLimit : RuntimeException("Тест остановлен: Android сообщил о сильном троттлинге или батарея достигла 43 °C.")

private class Telemetry(private val context: Context) : AutoCloseable {
    private val worker = Executors.newSingleThreadScheduledExecutor()
    val samples = CopyOnWriteArrayList<Sensor>()
    fun sample(): Sensor {
        val b = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val meter = context.getSystemService(BatteryManager::class.java)
        val power = context.getSystemService(PowerManager::class.java)
        return Sensor(
            SystemClock.elapsedRealtime(),
            b?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)?.takeIf { it in -100..850 },
            if (Build.VERSION.SDK_INT >= 29) power?.currentThermalStatus?.takeIf { it in 0..6 } else null,
            meter?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)?.takeIf { it > 0 },
            b?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0)?.takeIf { it in 2500..11000 },
            b?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1)?.takeIf { it >= 0 }?.let { it != 0 },
        )
    }
    fun begin(): Sensor {
        val start = sample()
        samples.add(start)
        worker.scheduleAtFixedRate({ runCatching { samples.add(sample()) } }, 1, 1, TimeUnit.SECONDS)
        return start
    }
    fun guard() { if (samples.lastOrNull()?.hot == true) throw HeatLimit() }
    override fun close() { worker.shutdownNow() }
}

private data class Run(val label: String, val span: Span, val stages: Map<String, Span>, val error: String?)
private class Stages(private val guard: () -> Unit) {
    private val open = mutableMapOf<String, Mark>()
    private val totals = linkedMapOf<String, Span>()
    private var speakerStage: String? = null
    var providers = "нет профиля"
        private set
    var reused = false
        private set

    fun resetRun() { open.clear(); totals.clear(); speakerStage = null; reused = false }

    private fun start(key: String) { open[key] = Mark.now() }
    private fun end(key: String) {
        open.remove(key)?.let { totals[key] = (totals[key] ?: Span(0, 0)) + Span.from(it) }
    }
    fun event(event: String) {
        val mark = event.substringBefore(' ')
        when (mark) {
            "BENCH_REUSE" -> reused = event.endsWith("true")
            "WINDOW_BEGIN" -> start("log-mel")
            "WINDOW_SKIP" -> end("log-mel")
            "FEATURES_END" -> end("log-mel")
            "DIARIZATION_STAGE" -> {
                val key = "speaker." + event.substringAfter("stage=")
                if (speakerStage != key) {
                    speakerStage?.let(::end)
                    start(key)
                    speakerStage = key
                }
            }
            "HTP_ENCODER_PROFILE" -> providers = event.substringAfter(' ')
            else -> if (mark in tracked) {
                val key = mark.substringBeforeLast('_')
                if (mark.endsWith("_BEGIN")) start(key) else end(key)
            }
        }
        guard()
    }

    fun finish() : Map<String, Span> {
        speakerStage?.let(::end)
        return totals.toMap()
    }

    companion object {
        private val tracked = listOf("MODEL_INIT", "ENCODER_SESSION", "DECODER_SESSION", "WINDOWING",
            "ENCODER_RUN", "DECODER_RUN", "DECODER_PREFIX").flatMap { listOf(it + "_BEGIN", it + "_END") }.toSet()
    }
}

/** Offline, foreground-only comparison. Neither recordings nor decoded text enter the report. */
internal class Benchmark(private val context: Context) {
    fun run(
        uri: Uri, mode: BenchMode, includeSpeakers: Boolean, npuFirst: Boolean,
        active: () -> Unit, progress: (String) -> Unit,
    ): String {
        val root = ModelStorage(context).selected()
        check(ModelStore(root, ModelCatalog.v4Fp32).isReady()) {
            "Сначала скачай GigaAM v4 FP32 или Hexagon в «Моделях». Это один и тот же комплект."
        }
        val segmentation = File(root, ModelCatalog.diarizationSegmentation.name)
        val embedding = File(root, ModelCatalog.diarizationEmbedding.name)
        check(!includeSpeakers || (segmentation.isFile && embedding.isFile)) {
            "Сначала скачай модели разделения спикеров или отключи эту галочку."
        }
        val retriever = MediaMetadataRetriever()
        val duration = try {
            retriever.setDataSource(context, uri)
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull()
        } finally { retriever.release() }
        require(duration != null && duration in 500..180_100) { "Для бенчмарка выбери аудио от 0,5 секунды до 3 минут." }
        progress("Декодирование записи для обоих режимов")
        val decodeStart = Mark.now()
        val clip = AudioImport(context).decode(uri)
        val decodeSpan = Span.from(decodeStart)
        check(clip.sampleRate > 0 && clip.samples.isNotEmpty())
        val audio = clip.samples.size.toDouble() / clip.sampleRate
        require(audio in 0.5..181.0) { "Нужна запись до 3 минут." }
        val report = StringBuilder()
        report.appendLine("GigaAM " + BuildConfig.VERSION_NAME + " / " + Build.MODEL + " / Android " + Build.VERSION.SDK_INT)
        report.appendLine("Input: " + f(audio) + " s; " + clip.sampleRate + " Hz. Decode once (not included below): " + decodeSpan.render())
        report.appendLine("Speaker separation and alignment: " + includeSpeakers + "; VAD model installed: " + ModelStore(root).vadModel.isFile)
        report.appendLine("Verbose diagnostics active: " + Diagnostics.enabled + ". CPU time is for this app process, not the whole phone.")
        report.appendLine("Rows: wall time / process CPU time / average CPU cores occupied. Nested phases must not be added together.")
        report.appendLine("Cold = new ORT session, not flushed OS cache. Warm = same session in memory. No compiled graph is written to disk.")
        report.appendLine("Temperature is battery sensor, not CPU/NPU die. Energy is approximate for the entire unplugged phone.")
        val choices = when (mode) {
            BenchMode.COMPARE -> if (npuFirst) listOf(true, false) else listOf(false, true)
            BenchMode.SOAK_CPU -> listOf(false)
            BenchMode.SOAK_NPU -> listOf(true)
        }
        val baselines = mutableMapOf<Boolean, String>()
        val warmMeans = mutableMapOf<Boolean, Span>()
        for (useNpu in choices) {
            active()
            val name = if (useNpu) "Hexagon, mixed HTP+CPU" else "CPU FP32"
            report.appendLine("\n=== " + name + " ===")
            val completed = mutableListOf<Run>()
            val pssBefore = android.os.Debug.getPss()
            var pssWithSession: Long? = null
            var stopped = false
            Telemetry(context).use { telemetry ->
                val first = telemetry.begin()
                val guard = { active(); telemetry.guard() }
                val stages = Stages(guard)
                try {
                    guard()
                    TranscriptionEngine(
                        context, root, diarizationPaths = {
                            if (includeSpeakers) segmentation.absolutePath to embedding.absolutePath else null
                        }, observe = stages::event,
                    ).use { engine ->
                        val model = JobModel(if (useNpu) ModelCatalog.v4Hexagon else ModelCatalog.v4Fp32)
                        var warmStart = SystemClock.elapsedRealtime()
                        for (i in 0 until (if (mode == BenchMode.COMPARE) 3 else 200)) {
                            guard()
                            val label = if (i == 0) "cold" else "warm " + i
                            progress(name + " · " + label)
                            stages.resetRun()
                            val at = Mark.now()
                            var error: String? = null
                            try {
                                var result = engine.transcribe(model, clip, object : TranscriptionListener {
                                    override fun onPreparingModel(preparing: Boolean) {
                                        if (preparing) progress(name + " · подготовка модели")
                                        else progress(name + " · " + label)
                                    }
                                    override fun onProgress(processedSeconds: Double) { guard() }
                                })
                                guard()
                                if (includeSpeakers && result.segments.isNotEmpty()) {
                                    progress(name + " · спикеры · " + label)
                                    result = engine.assignSpeakers(model, clip, result, null) { guard() }
                                }
                                guard()
                                if (i == 0) baselines[useNpu] = result.text
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: HeatLimit) {
                                stopped = true
                                error = e.message
                            } catch (e: Exception) {
                                error = "Не завершено: " + e.javaClass.simpleName + ". Проверь расширенный журнал."
                                Diagnostics.error("BENCHMARK_" + name, e)
                            } catch (e: LinkageError) {
                                error = "Нативная библиотека не запустилась: " + e.javaClass.simpleName
                                Diagnostics.error("BENCHMARK_" + name, e)
                            }
                            val elapsed = Span.from(at)
                            completed.add(Run(label + " reused=" + stages.reused, elapsed, stages.finish(), error))
                            if (i == 0) {
                                if (error == null) pssWithSession = android.os.Debug.getPss().takeIf { it > 0 }
                                warmStart = SystemClock.elapsedRealtime()
                                if (useNpu) report.appendLine("Actual encoder profile: " + stages.providers)
                            }
                            if (error != null) break
                            if (mode != BenchMode.COMPARE && i > 0 &&
                                SystemClock.elapsedRealtime() - warmStart >= 120_000L) break
                        }
                    }
                } catch (e: HeatLimit) {
                    stopped = true
                    report.appendLine(e.message)
                }
                val last = telemetry.sample()
                val sensor = (telemetry.samples + last)
                for ((label, span, phases, error) in completed) {
                    report.appendLine(label + ": " + span.render() + " · " + if (error == null && span.wall > 0)
                        f(audio * 1000 / span.wall) + "x realtime" else "incomplete")
                    for ((key, value) in phases) report.appendLine("  " + key + ": " + value.render())
                    error?.let(report::appendLine)
                }
                val warm = completed.filter { it.error == null && it.label.startsWith("warm") }.map { it.span }
                if (warm.isNotEmpty()) {
                    val mean = Span(warm.sumOf { it.wall } / warm.size, warm.sumOf { it.cpu } / warm.size)
                    warmMeans[useNpu] = mean
                    report.appendLine("Warm mean (" + warm.size + "): " + mean.render())
                }
                if (pssBefore > 0 && pssWithSession != null) {
                    report.appendLine("Process PSS before/with session, MiB: " +
                        f(pssBefore / 1024.0) + "/" + f(checkNotNull(pssWithSession) / 1024.0) +
                        " (includes app and mapped/shared pages; not NPU memory).")
                }
                report.appendLine("Battery temp start/max/end °C: " + listOf(first.temp, sensor.mapNotNull { it.temp }.maxOrNull(), last.temp)
                    .joinToString("/") { if (it == null) "n/a" else f(it / 10.0) })
                report.appendLine("Android thermal status max: " + (sensor.mapNotNull { it.thermal }.maxOrNull()?.toString() ?: "n/a") +
                    " (0 none; 1 light; 2 moderate; 3 severe).")
                val drop = first.charge?.let { a -> last.charge?.let { b -> a - b } }
                val volts = sensor.mapNotNull { it.voltage }.takeIf { it.isNotEmpty() }?.average()?.div(1000)
                if (drop != null && drop > 0 && volts != null && sensor.all { it.plugged == false }) {
                    report.appendLine("Battery counter, whole phone: " + f(drop / 1000.0) + " mAh / ~" +
                        f(drop / 1000.0 * volts) + " mWh. Short-run readings may be noisy.")
                } else report.appendLine("Battery energy unavailable or no measurable discharge.")
            }
            if (stopped) break
        }
        val cpu = warmMeans[false]
        val npu = warmMeans[true]
        if (cpu != null && npu != null && npu.wall > 0 && cpu.cpu > 0) {
            report.appendLine("\nWarm CPU/NPU wall speedup: " + f(cpu.wall.toDouble() / npu.wall) + "x")
            report.appendLine("Warm app CPU time reduction: " + f(100.0 * (cpu.cpu - npu.cpu) / cpu.cpu) + " %")
        }
        if (baselines.containsKey(false) && baselines.containsKey(true)) {
            report.appendLine("Exact text match between CPU and Hexagon: " + (baselines[false] == baselines[true]) +
                " (not an accuracy score; no ground-truth transcript).")
        }
        return report.toString()
    }

    fun file(report: String): File {
        val directory = File(context.cacheDir, "shared_diagnostics").apply { mkdirs() }
        return File.createTempFile("gigaam-benchmark-", ".txt", directory).apply { writeText(report) }
    }
}
