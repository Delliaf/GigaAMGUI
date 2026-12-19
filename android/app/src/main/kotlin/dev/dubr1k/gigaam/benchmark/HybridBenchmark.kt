package dev.dubr1k.gigaam.benchmark

import android.content.Context
import android.os.Debug
import android.os.Process
import android.os.SystemClock
import dev.dubr1k.gigaam.core.asr.GigaAmRnntRecognizer
import dev.dubr1k.gigaam.core.asr.RecognitionResult
import dev.dubr1k.gigaam.core.asr.Recognizer
import dev.dubr1k.gigaam.core.asr.SileroVad
import dev.dubr1k.gigaam.core.asr.TranscriptionListener
import dev.dubr1k.gigaam.core.asr.TranscriptionPipeline
import dev.dubr1k.gigaam.core.asr.TranscriptSegment
import dev.dubr1k.gigaam.core.asr.Vocabulary
import dev.dubr1k.gigaam.core.media.AudioClip
import dev.dubr1k.gigaam.core.models.ModelCatalog
import dev.dubr1k.gigaam.diagnostics.Diagnostics
import dev.dubr1k.gigaam.models.ModelStore
import dev.dubr1k.gigaam.transcription.HexagonEncoder
import java.io.File
import java.util.concurrent.atomic.AtomicReference

/**
 * Experimental ASR-only queue. One pipeline/VAD and exactly one result per window.
 * A dedicated worker creates the HTP session; only the benchmark thread calls inference/close.
 */
internal class HybridBenchmark(private val context: Context, private val root: File) {
    fun run(clip: AudioClip, report: StringBuilder, guard: () -> Unit, progress: (String) -> Unit) {
        val manager = context.getSystemService(android.app.ActivityManager::class.java)
        val memory = android.app.ActivityManager.MemoryInfo()
        if (manager != null) {
            manager.getMemoryInfo(memory)
            report.appendLine("Available system memory before hybrid, MiB: " + memory.availMem / (1024 * 1024))
            if (memory.lowMemory || memory.availMem < 5_000_000_000L) {
                report.appendLine("Hybrid skipped: requires at least 5 GB available RAM before overlapping the two sessions.")
                return
            }
        }
        val store = ModelStore(root, ModelCatalog.v4Fp32)
        val vocabulary = Vocabulary.parse(checkNotNull(store.vocabulary).readText())
        val advance = checkNotNull(store.advance).absolutePath
        val primary = store.primary.absolutePath
        val start = SystemClock.elapsedRealtime()
        val cpuStart = Process.getElapsedCpuTime()
        fun elapsed() = SystemClock.elapsedRealtime() - start
        fun trace(mode: String, e: String) = Diagnostics.event("HYBRID_" + mode + " " + e)
        fun create(npu: Boolean): GigaAmRnntRecognizer {
            val label = if (npu) "HTP" else "CPU"
            val hx = if (npu) HexagonEncoder(context) { trace(label, it) } else null
            return GigaAmRnntRecognizer(primary, advance, vocabulary,
                encoderWindowFrames = hx?.let { HexagonEncoder.FRAMES },
                setupEncoder = hx?.let { it::configure },
                verifyEncoder = hx?.let { it::verify },
                trace = { trace(label, it) },
                verboseOrt = Diagnostics.enabled)
        }
        var cpu: GigaAmRnntRecognizer? = null
        val ready = AtomicReference<GigaAmRnntRecognizer?>()
        val failure = AtomicReference<String?>()
        var readyAt: Long? = null
        var firstHtp: Long? = null
        var firstText: Long? = null
        var cpuWindows = 0
        var npuWindows = 0
        var noMoreHtp = false
        var peakPss = Debug.getPss()
        var worker: Thread? = null
        var detector: SileroVad? = null
        var doneAt: Long? = null
        val rows = mutableListOf<String>()
        var error: String? = null
        val selector = object : Recognizer {
            override fun recognize(features: Array<FloatArray>): RecognitionResult {
                guard()
                // If CPU already finished the previous window, a ready HTP session can own this one.
                val htp = if (noMoreHtp) null else ready.get()
                if (htp != null && cpuWindows > 0) {
                    if (firstHtp == null) peakPss = maxOf(peakPss, Debug.getPss())
                    try {
                        val result = htp.recognize(features)
                        ++npuWindows
                        if (firstHtp == null) {
                            firstHtp = elapsed()
                            trace("HTP", "HANDOVER first_result_ms=" + firstHtp)
                            runCatching { cpu?.close() }
                            cpu = null
                        }
                        return result
                    } catch (e: Exception) {
                        if (e is kotlinx.coroutines.CancellationException) throw e
                        noMoreHtp = true
                        failure.set(e.javaClass.simpleName)
                        Diagnostics.error("HYBRID_HTP_INFERENCE", e)
                    } catch (e: LinkageError) {
                        noMoreHtp = true
                        failure.set(e.javaClass.simpleName)
                        Diagnostics.error("HYBRID_HTP_INFERENCE", e)
                    }
                }
                val host = cpu ?: create(false).also { cpu = it }
                val result = host.recognize(features)
                ++cpuWindows
                return result
            }
        }
        try {
            guard()
            progress("Быстрый старт: CPU начинает, Hexagon готовится параллельно")
            worker = Thread({
                try {
                    // Publish only after the constructor has finished. No inference on this thread.
                    val session = create(true)
                    readyAt = elapsed()
                    ready.set(session)
                    trace("HTP", "READY ms=" + readyAt)
                } catch (e: Exception) {
                    failure.set(e.javaClass.simpleName)
                    Diagnostics.error("HYBRID_HTP_PREP", e)
                } catch (e: LinkageError) {
                    failure.set(e.javaClass.simpleName)
                    Diagnostics.error("HYBRID_HTP_PREP", e)
                }
            }, "gigaam-benchmark-hybrid-htp").also { it.start() }
            detector = if (store.vadModel.isFile) SileroVad(store.vadModel.absolutePath, intraOpThreads = 1) else null
            val pipeline = TranscriptionPipeline(selector, vad = detector, trace = { trace("PIPELINE", it) })
            for (i in 0 until 48) {
                guard()
                val a = elapsed()
                val c = cpuWindows
                val n = npuWindows
                pipeline.transcribe(clip, object : TranscriptionListener {
                    override fun onSegment(segment: TranscriptSegment) {
                        if (firstText == null) firstText = elapsed()
                    }
                    override fun onProgress(processedSeconds: Double) { guard() }
                })
                rows += "File " + (i + 1) + ": start=" + a + " ms; done=" + elapsed() + " ms; CPU windows=" +
                    (cpuWindows - c) + "; verified HTP windows=" + (npuWindows - n)
                if (failure.get() != null || elapsed() >= 45_000 ||
                    (npuWindows > n && n > 0)) break
                progress("Быстрый старт: файлов " + (i + 1) + " · окон CPU " + cpuWindows + " / Hexagon " + npuWindows)
            }
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            error = e.javaClass.simpleName
            Diagnostics.error("HYBRID_STOP", e)
        } finally {
            doneAt = elapsed()
            // ORT createSession is synchronous native work; don't abandon a running worker.
            // This wait is reported separately from text completion, conservatively before any new test.
            worker?.let {
                var interrupted = false
                while (it.isAlive) {
                    try { it.join() } catch (_: InterruptedException) { interrupted = true }
                }
                if (interrupted) Thread.currentThread().interrupt()
            }
            runCatching { ready.getAndSet(null)?.close() }
            runCatching { cpu?.close() }
            runCatching { detector?.close() }
        }
        report.appendLine("Hybrid: same audio repeated as a short queue. ASR only; no speaker assignment or text saved.")
        report.appendLine("Clock starts before backend preparation; audio decode excluded.")
        report.appendLine("First nonblank text ms: " + (firstText ?: "n/a"))
        report.appendLine("HTP ready ms: " + (readyAt ?: "n/a") + "; first verified HTP result ms: " + (firstHtp ?: "n/a"))
        report.appendLine("Queue processing ended ms: " + doneAt + "; including session cleanup ms: " + elapsed())
        report.appendLine("Process CPU spent incl prep/cleanup ms: " + (Process.getElapsedCpuTime() - cpuStart) +
            "; peak sampled PSS KiB: " + peakPss)
        report.appendLine("CPU windows=" + cpuWindows + "; verified HTP windows=" + npuWindows +
            "; HTP failure=" + (failure.get() ?: "none") + "; stop=" + (error ?: "none"))
        if (npuWindows == 0) report.appendLine("No handover confirmed: never count this as an NPU speedup.")
        rows.forEach { report.appendLine(it) }
    }
}
