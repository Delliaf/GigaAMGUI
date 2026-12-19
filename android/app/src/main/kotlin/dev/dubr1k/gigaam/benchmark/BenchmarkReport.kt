package dev.dubr1k.gigaam.benchmark

import android.content.Context
import android.util.AtomicFile
import java.io.File

/** One bounded, private result. No recording or transcript is saved here. */
internal object BenchmarkReport {
    const val NAME = "gigaam-benchmark-latest.txt"
    private const val MAX_BYTES = 512 * 1024
    fun file(context: Context) = File(File(context.filesDir, "benchmark"), NAME)

    fun archive(context: Context) = File(file(context).parentFile, "GigaAM-benchmark-latest.zip")

    @Synchronized
    fun save(context: Context, report: String) {
        val bytes = report.toByteArray()
        require(bytes.isNotEmpty() && bytes.size <= MAX_BYTES)
        val file = AtomicFile(file(context))
        val out = file.startWrite()
        try {
            out.write(bytes)
            file.finishWrite(out)
        } catch (e: Exception) {
            file.failWrite(out)
            throw e
        }
    }

    @Synchronized
    fun read(context: Context): String? {
        val path = file(context)
        if (!path.isFile) return null
        return AtomicFile(path).openRead().bufferedReader().use { it.readText() }
            .takeIf { it.isNotBlank() }
    }
}
