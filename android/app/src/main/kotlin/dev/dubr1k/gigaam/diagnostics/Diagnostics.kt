package dev.dubr1k.gigaam.diagnostics

import dev.dubr1k.gigaam.benchmark.BenchmarkReport
import android.content.Context
import android.os.Build
import android.os.Process
import dev.dubr1k.gigaam.BuildConfig
import java.io.File
import java.time.Instant
import java.util.concurrent.TimeUnit
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** Explicit opt-in; stores neither audio, user filenames nor recognized text. */
internal object Diagnostics {
    private const val LOG_LIMIT = 4L * 1024 * 1024
    private const val PROFILE_LIMIT = 12L * 1024 * 1024
    private const val PROFILE_COUNT = 5
    private lateinit var app: Context
    @Volatile private var captureEnabled = false
    @Volatile private var benchmarkCapture = false
    val enabled: Boolean get() = captureEnabled || benchmarkCapture
    private val lock = Any()
    private val root get() = File(app.filesDir, "hexagon_diagnostics")
    private val log get() = File(root, "events.txt")

    fun init(context: Context) {
        app = context.applicationContext
        captureEnabled = app.getSharedPreferences("diagnostics", 0).getBoolean("enabled", false)
        event("APP_START version=" + BuildConfig.VERSION_NAME)
    }

    fun setCapture(value: Boolean) {
        if (!::app.isInitialized) return
        if (!value) event("CAPTURE_STOP")
        captureEnabled = value
        app.getSharedPreferences("diagnostics", 0).edit().putBoolean("enabled", value).apply()
        if (value) event("CAPTURE_START version=" + BuildConfig.VERSION_NAME +
            " SDK=" + Build.VERSION.SDK_INT + " model=" + Build.MODEL +
            " soc=" + if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "unknown")
    }

    fun beginBenchmarkCapture(): Long = synchronized(lock) {
        benchmarkCapture = true
        System.currentTimeMillis().also { event("FULL_BENCHMARK_BEGIN") }
    }

    fun endBenchmarkCapture() = synchronized(lock) {
        event("FULL_BENCHMARK_END")
        benchmarkCapture = false
    }

    private val links = Regex("""(?:https?|content|file)://[^\s"'<>]+""", RegexOption.IGNORE_CASE)
    private val paths = Regex("""(?<![:\w])/(?:data|storage|sdcard|mnt|proc)/[^\s"'<>]+""")
    private fun sanitize(value: String): String = paths.replace(links.replace(value, "[uri]"), "[path]")
        .replace('\r', ' ').replace('\n', ' ').take(2000)

    fun event(message: String) {
        if (!enabled || !::app.isInitialized) return
        synchronized(lock) {
            runCatching {
                root.mkdirs()
                if (log.length() >= LOG_LIMIT) {
                    val previous = File(root, "previous.txt")
                    previous.delete()
                    if (!log.renameTo(previous)) return@runCatching
                }
                log.appendText(Instant.now().toString() + " " + sanitize(message) + "\n")
            }
        }
    }

    fun error(stage: String, e: Throwable) {
        if (!enabled) return
        // Model and QNN diagnostics are useful, but arbitrary app exceptions
        // can embed user input. Store exception types and call sites by default.
        event("ERROR stage=" + stage + " type=" + e.javaClass.name)
        if (e is ai.onnxruntime.OrtException) event("ORT_DETAIL " + e.message.orEmpty())
        var cause: Throwable? = e
        repeat(3) {
            val current = cause ?: return
            event("CAUSE " + current.javaClass.name)
            current.stackTrace.take(24).forEach { frame -> event("AT " + frame) }
            cause = current.cause
        }
    }

    inline fun <T> timed(stage: String, fields: String = "", action: () -> T): T {
        if (!enabled) return action()
        val at = System.nanoTime()
        event("BEGIN " + stage + " " + fields)
        try {
            return action().also { event("END " + stage + " ms=" + msSince(at)) }
        } catch (e: Exception) {
            event("FAILED " + stage + " ms=" + msSince(at))
            error(stage, e)
            throw e
        } catch (e: LinkageError) {
            error(stage, e)
            throw e
        }
    }

    fun msSince(at: Long): Long = (System.nanoTime() - at) / 1_000_000L

    fun saveProfile(profile: File, kind: String) {
        if (!enabled || !::app.isInitialized) return
        synchronized(lock) {
            runCatching {
                root.mkdirs()
                if (profile.length() > PROFILE_LIMIT) {
                    event("PROFILE_OMITTED kind=" + kind + " bytes=" + profile.length())
                    return@runCatching
                }
                val name = if (kind == "probe") "probe" else "encoder"
                profile.copyTo(File(root, "ort-" + System.currentTimeMillis() + "-" + System.nanoTime() + "-" + name + ".json"))
                root.listFiles().orEmpty().filter { it.name.startsWith("ort-") }
                    .sortedByDescending { it.lastModified() }.drop(PROFILE_COUNT).forEach { it.delete() }
            }
        }
    }

    fun clear() = synchronized(lock) {
        root.listFiles().orEmpty().filter {
            it.name == "events.txt" || it.name == "previous.txt" || it.name.startsWith("ort-")
        }.forEach { it.delete() }
        event("LOG_CLEARED")
    }

    fun recent(): String = synchronized(lock) {
        runCatching { if (log.isFile) log.useLines { it.toList().takeLast(28).joinToString("\n") } else "" }
            .getOrDefault("")
    }

    fun export(benchmarkSince: Long? = null, includesBenchmarkText: Boolean = false): File {
        val dest = File(app.cacheDir, "shared_diagnostics").apply { mkdirs() }
        val stamp = System.currentTimeMillis()
        val temporary = File(dest, "runtime-" + stamp + ".tmp")
        val archive = if (benchmarkSince == null) File(dest, "GigaAM-diagnostics-" + stamp + ".zip")
                      else File.createTempFile("gigaam-benchmark-", ".tmp", BenchmarkReport.archive(app).parentFile!!.apply { mkdirs() })
        event("EXPORT_ZIP")
        try {
            val status = captureNative(temporary, benchmarkSince)
            synchronized(lock) {
                ZipOutputStream(archive.outputStream().buffered()).use { zip ->
                    zip.putNextEntry(ZipEntry("about.txt"))
                    zip.write(("GigaAM " + BuildConfig.VERSION_NAME + "\nSDK=" + Build.VERSION.SDK_INT +
                        " model=" + Build.MODEL + "\n" +
                        "Opt-in app events and ORT profiles. No audio. The saved benchmark TXT may contain recognized text only if explicitly enabled.\n" +
                        (if (includesBenchmarkText) "Recognized text was requested for this benchmark.\n" else "") +
                        "Native log is limited to this process and ML tags: " + status + "\n" +
                        "ORT per-node traces cover the probe and first encoder inference of each captured session.\n")
                        .toByteArray())
                    zip.closeEntry()
                    val cutoff = benchmarkSince?.let(Instant::ofEpochMilli)
                    root.listFiles().orEmpty().sortedBy { it.name }.forEach { file ->
                        if (!file.isFile || (file.name !in setOf("events.txt", "previous.txt") &&
                                !file.name.startsWith("ort-"))) return@forEach
                        val isProfile = file.name.startsWith("ort-")
                        if (isProfile && benchmarkSince != null &&
                            (file.name.split('-').getOrNull(1)?.toLongOrNull() ?: 0L) < benchmarkSince) return@forEach
                        zip.putNextEntry(ZipEntry(file.name))
                        if (cutoff == null || isProfile) file.inputStream().use { it.copyTo(zip) }
                        else file.useLines { lines ->
                            for (line in lines) {
                                val time = runCatching { Instant.parse(line.substringBefore(' ')) }.getOrNull()
                                if (time != null && !time.isBefore(cutoff)) zip.write((line + "\n").toByteArray())
                            }
                        }
                        zip.closeEntry()
                    }
                    BenchmarkReport.read(app)?.let { report ->
                        zip.putNextEntry(ZipEntry(BenchmarkReport.NAME))
                        zip.write(report.toByteArray())
                        zip.closeEntry()
                    }
                    if (temporary.isFile) {
                        zip.putNextEntry(ZipEntry("native-log.txt"))
                        temporary.useLines { lines ->
                            lines.take(3000).forEach { line -> zip.write((sanitize(line) + "\n").toByteArray()) }
                        }
                        zip.closeEntry()
                    }
                }
            }
            if (benchmarkSince != null) {
                val target = BenchmarkReport.archive(app)
                java.nio.file.Files.move(archive.toPath(), target.toPath(),
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE, java.nio.file.StandardCopyOption.REPLACE_EXISTING)
                return target
            }
            dest.listFiles().orEmpty().filter { it != archive && it.name.endsWith(".zip") }
                .sortedByDescending { it.lastModified() }.drop(2).forEach { it.delete() }
            return archive
        } catch (e: Exception) {
            archive.delete()
            throw e
        } finally {
            temporary.delete()
        }
    }

    private fun captureNative(file: File, since: Long?): String = runCatching {
        val selection = if (since == null) listOf("-d", "-t", "2500") else listOf("-d", "-T",
            java.text.SimpleDateFormat("MM-dd HH:mm:ss.SSS", java.util.Locale.US).format(java.util.Date(since)))
        val proc = ProcessBuilder(listOf("/system/bin/logcat") + selection + listOf(
            "--pid=" + Process.myPid(),
            "-v", "threadtime", "-s", "onnxruntime:V", "Qnn:V", "QNN:V",
            "QnnHtp:V", "adsprpc:V", "cdsprpc:V", "GigaAMHexagon:V",
        )).redirectErrorStream(true).redirectOutput(file).start()
        if (!proc.waitFor(5, TimeUnit.SECONDS)) {
            proc.destroyForcibly()
            "timed out"
        } else "exit=" + proc.exitValue()
    }.getOrElse { "unavailable (" + it.javaClass.simpleName + ")" }
}
