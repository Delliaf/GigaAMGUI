package dev.dubr1k.gigaam.transcription

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OrtLoggingLevel
import dev.dubr1k.gigaam.diagnostics.Diagnostics
import ai.onnxruntime.qnnpluginep.getEpName
import ai.onnxruntime.qnnpluginep.getLibraryPath
import android.content.Context
import android.system.Os
import android.util.Log
import java.io.File

/**
 * Qualcomm HTP runs only the encoder. Unsupported shape/control operators can
 * stay on CPU, but an entirely CPU execution is an error, not a successful NPU run.
 */
internal class HexagonEncoder(private val context: Context, private val observe: ((String) -> Unit)? = null) {
    private val cache = context.cacheDir
    private var verified = false
    private var failed = false

    fun configure(environment: OrtEnvironment, options: OrtSession.SessionOptions) {
        useHtp(context, environment, options)
        Diagnostics.event("HTP_ENCODER_OPTIONS batch=1 seq_len=" + FRAMES + " backend=htp cpu_partition_allowed=true")
        options.setSymbolicDimensionValue("batch_size", 1L)
        options.setSymbolicDimensionValue("seq_len", FRAMES.toLong())
        options.enableProfiling(File(cache, "gigaam-htp-" + System.nanoTime()).absolutePath)
    }

    fun verify(session: OrtSession) {
        check(!failed) { "Энкодер на Hexagon не подтверждён. Выбери режим CPU." }
        if (verified) return
        val counts = profileCounts(session, "encoder") { timing ->
            Diagnostics.event(timing)
            observe?.invoke(timing)
        }
        val summary = "HTP_ENCODER_PROFILE qnn=" + counts.first + " cpu=" + counts.second
        Diagnostics.event(summary)
        observe?.invoke(summary)
        failed = counts.first == 0
        check(!failed) { "Энкодер не выполнил ни одного узла на Hexagon. Выбери GigaAM v4 FP32 (CPU)." }
        verified = true
        Log.i(TAG, "HTP verified; QNN events=" + counts.first + " CPU events=" + counts.second)
    }

    companion object {
        const val FRAMES = 2240
        const val TAG = "GigaAMHexagon"
        private val qnn = Regex(""""provider"\s*:\s*"QNNExecutionProvider"""")
        private val host = Regex(""""provider"\s*:\s*"CPUExecutionProvider"""")
        private var registered = false

        private fun profileCounts(session: OrtSession, kind: String, onTiming: ((String) -> Unit)? = null): Pair<Int, Int> {
            val profile = File(session.endProfiling())
            return try {
                var npu = 0
                var cpu = 0
                profile.forEachLine { line ->
                    if (qnn.containsMatchIn(line)) npu++
                    if (host.containsMatchIn(line)) cpu++
                }
                if (onTiming != null && profile.length() in 1..2_097_152) {
                    val summary = runCatching {
                        val arr = org.json.JSONArray(profile.readText())
                        val totals = linkedMapOf<String, Long>()
                        val keys = mapOf("model_run" to "model_run_us", "model_loading_uri" to "model_read_us",
                            "session_initialization" to "session_init_us", "QNN (finalize) time" to "qnn_finalize_us",
                            "QNN (execute) time" to "qnn_execute_us", "Accelerator (execute) time" to "accelerator_execute_us")
                        for (i in 0 until arr.length()) {
                            val obj = arr.optJSONObject(i) ?: continue
                            val key = keys[obj.optString("name")] ?: continue
                            val duration = obj.optLong("dur", -1)
                            if (duration >= 0) totals[key] = (totals[key] ?: 0) + duration
                        }
                        totals.entries.joinToString(" ") { it.key + "=" + it.value }
                    }.getOrNull()
                    if (!summary.isNullOrBlank()) onTiming("HTP_ENCODER_TIMING " + summary)
                }
                Diagnostics.saveProfile(profile, kind)
                npu to cpu
            } finally {
                profile.delete()
            }
        }

        private fun useHtp(context: Context, environment: OrtEnvironment, options: OrtSession.SessionOptions) {
            register(context, environment)
            val devices = environment.epDevices.filter { it.epName == getEpName() }
            check(devices.isNotEmpty()) { "Qualcomm HTP не найден. Выбери GigaAM v4 FP32 (CPU)." }
            Diagnostics.event("QNN_DEVICES count=" + devices.size + " selected=htp")
            if (Diagnostics.enabled) {
                options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE)
                options.setSessionLogVerbosityLevel(1)
            }
            options.addExecutionProvider(devices, mapOf("backend_type" to "htp"))
        }

        /** No microphone, network or speech-model download is needed for this test. */
        fun smoke(context: Context, bytes: ByteArray): Pair<Int, Int> = Diagnostics.timed("NPU_PROBE", "graph=Sigmoid shape=1x5") {
            val environment = OrtEnvironment.getEnvironment()
            OrtSession.SessionOptions().use { options ->
                useHtp(context, environment, options)
                options.enableProfiling(File(context.cacheDir, "gigaam-htp-probe-" + System.nanoTime()).absolutePath)
                environment.createSession(bytes, options).use { session ->
                    val input = floatArrayOf(-2f, -1f, 0f, 1f, 2f)
                    ai.onnxruntime.OnnxTensor.createTensor(
                        environment, java.nio.FloatBuffer.wrap(input), longArrayOf(1, 5),
                    ).use { tensor ->
                        session.run(mapOf("X" to tensor)).use { result ->
                            val actual = (result.get(0) as ai.onnxruntime.OnnxTensor).floatBuffer
                            for (i in input.indices) {
                                val expected = 1.0 / (1.0 + kotlin.math.exp(-input[i].toDouble()))
                                check(kotlin.math.abs(actual.get(i) - expected) < 0.003) { "Unexpected HTP result" }
                            }
                        }
                    }
                    val counts = profileCounts(session, "probe")
                    Diagnostics.event("NPU_PROBE_PROFILE qnn=" + counts.first + " cpu=" + counts.second)
                    Log.i(TAG, "HTP_PROBE QNN events=" + counts.first + " CPU events=" + counts.second)
                    check(counts.first > 0) {
                        "Тест отработал только на CPU. QNN: " + counts.first + ", CPU: " + counts.second
                    }
                    counts
                }
            }
        }

        @Synchronized
        private fun register(context: Context, environment: OrtEnvironment) {
            if (registered) return
            // FastRPC resolves the DSP skeleton from real files, not from an APK.
            val nativeDir = context.applicationInfo.nativeLibraryDir
            val htpLibrary = File(nativeDir, "libQnnHtp.so")
            check(htpLibrary.isFile && htpLibrary.canRead()) {
                "Библиотеки HTP не распакованы. Установи полный ARM64 APK."
            }
            val dspPaths = listOf(
                nativeDir,
                Os.getenv("ADSP_LIBRARY_PATH").orEmpty(),
                "/odm/lib/rfsa/adsp",
                "/vendor/lib/rfsa/adsp",
                "/system/lib/rfsa/adsp",
                "/system/vendor/lib/rfsa/adsp",
                "/dsp",
            ).flatMap { it.split(';') }.filter { it.isNotBlank() }.distinct()
            Os.setenv("ADSP_LIBRARY_PATH", dspPaths.joinToString(";"), true)
            Log.i(TAG, "HTP loader: native files available; V81 skel=" +
                File(nativeDir, "libQnnHtpV81Skel.so").canRead())
            Diagnostics.event("FASTRPC native=true v81_skel=" + File(nativeDir, "libQnnHtpV81Skel.so").canRead() +
                " v81_stub=" + File(nativeDir, "libQnnHtpV81Stub.so").canRead() + " search_entries=" + dspPaths.size)
            Diagnostics.timed("QNN_REGISTER") {
                environment.registerExecutionProviderLibrary("QNNExecutionProvider", getLibraryPath())
            }
            registered = true
        }
    }
}
