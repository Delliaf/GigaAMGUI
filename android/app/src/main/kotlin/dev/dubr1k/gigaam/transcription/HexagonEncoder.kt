package dev.dubr1k.gigaam.transcription

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.qnnpluginep.getEpName
import ai.onnxruntime.qnnpluginep.getLibraryPath
import android.util.Log
import java.io.File

/**
 * Qualcomm HTP runs only the encoder. Unsupported shape/control operators can
 * stay on CPU, but an entirely CPU execution is an error, not a successful NPU run.
 */
internal class HexagonEncoder(private val cache: File) {
    private var verified = false
    private var failed = false

    fun configure(environment: OrtEnvironment, options: OrtSession.SessionOptions) {
        useHtp(environment, options)
        options.setSymbolicDimensionValue("batch_size", 1L)
        options.setSymbolicDimensionValue("seq_len", FRAMES.toLong())
        options.enableProfiling(File(cache, "gigaam-htp-" + System.nanoTime()).absolutePath)
    }

    fun verify(session: OrtSession) {
        check(!failed) { "Энкодер на Hexagon не подтверждён. Выбери режим CPU." }
        if (verified) return
        val profile = File(session.endProfiling())
        val counts = try {
            var npu = 0
            var cpu = 0
            profile.forEachLine { line ->
                if (qnn.containsMatchIn(line)) npu++
                if (host.containsMatchIn(line)) cpu++
            }
            npu to cpu
        } finally {
            profile.delete()
        }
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

        private fun useHtp(environment: OrtEnvironment, options: OrtSession.SessionOptions) {
            register(environment)
            val devices = environment.epDevices.filter { it.epName == getEpName() }
            check(devices.isNotEmpty()) { "Qualcomm HTP не найден. Выбери GigaAM v4 FP32 (CPU)." }
            options.addExecutionProvider(devices, mapOf("backend_type" to "htp"))
        }

        /** No microphone, network or speech-model download is needed for this test. */
        fun smoke(bytes: ByteArray) {
            val environment = OrtEnvironment.getEnvironment()
            OrtSession.SessionOptions().use { options ->
                useHtp(environment, options)
                options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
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
                }
            }
            Log.i(TAG, "HTP_SMOKE_OK (CPU fallback disabled)")
        }

        @Synchronized
        private fun register(environment: OrtEnvironment) {
            if (registered) return
            environment.registerExecutionProviderLibrary("QNNExecutionProvider", getLibraryPath())
            registered = true
        }
    }
}
