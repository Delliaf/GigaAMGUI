package dev.dubr1k.gigaam.benchmark

import android.content.Context
import android.os.SystemClock
import dev.dubr1k.gigaam.R
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

internal data class CpuTicks(val total: Long, val idle: Long) {
    fun since(earlier: CpuTicks): Double? {
        val span = total - earlier.total
        val idleSpan = idle - earlier.idle
        if (span <= 0 || idleSpan !in 0..span) return null
        return (span - idleSpan) * 100.0 / span
    }

    companion object {
        fun parse(fields: List<String>): CpuTicks? {
            val ticks = fields.take(8).map { it.toLongOrNull()?.takeIf { n -> n >= 0 } ?: return null }
            if (ticks.size < 4) return null
            return CpuTicks(ticks.sum(), ticks[3] + (ticks.getOrNull(4) ?: 0L))
        }
    }
}

internal fun gpuBusyRatio(fields: List<String>): Double? {
    val busy = fields.getOrNull(0)?.toLongOrNull() ?: return null
    val total = fields.getOrNull(1)?.toLongOrNull() ?: return null
    return if (total > 0 && busy in 0..total) busy * 100.0 / total else null
}

private data class Snapshot(
    val t: Long, val ticks: Map<Int, CpuTicks>, val khz: Map<Int, Long>,
    val gpuHz: Long?, val gpuBusy: Double?, val power: List<String>, val dsp: List<String>,
)

internal class DeviceSampler private constructor(private val child: java.lang.Process) : AutoCloseable {
    private val ready = CountDownLatch(1)
    private val data = CopyOnWriteArrayList<Snapshot>()
    @Volatile private var uid: Int? = null
    private val reader = Thread {
        val ticks = mutableMapOf<Int, CpuTicks>()
        val khz = mutableMapOf<Int, Long>()
        var gpuHz: Long? = null
        var busy: Double? = null
        val power = mutableListOf<String>()
        val dsp = mutableListOf<String>()
        try {
            child.inputStream.bufferedReader().useLines { lines ->
                for (line in lines) {
                    if (line.length > 1024) continue
                    val p = line.trim().split(SPACE)
                    when (p.firstOrNull()) {
                        "READY" -> { uid = p.getOrNull(1)?.toIntOrNull(); ready.countDown() }
                        "CPU" -> core(p)?.let { n -> CpuTicks.parse(p.drop(2))?.let { ticks[n] = it } }
                        "FREQ" -> core(p)?.let { n ->
                            p.getOrNull(2)?.toLongOrNull()?.takeIf { it > 0 }?.let { khz[n] = it }
                        }
                        "GPUHZ" -> gpuHz = p.getOrNull(1)?.toLongOrNull()?.takeIf { it > 0 }
                        "GPUPCT" -> busy = p.getOrNull(1)?.trimEnd('%')?.toDoubleOrNull()?.takeIf { it in 0.0..100.0 }
                        "GPUBUSY" -> busy = gpuBusyRatio(p.drop(1))
                        "POWER" -> if (power.size < 70 && p.size >= 5 &&
                            p.drop(1).all { it.matches(POWER_FIELD) }) power += p.drop(1).joinToString(" ")
                        "DSP" -> if (dsp.size < 30 && p.size >= 4 &&
                            p.drop(1).all { it.matches(POWER_FIELD) }) dsp += p.drop(1).joinToString(" ")
                        "END" -> {
                            if (data.size < 600) data += Snapshot(SystemClock.elapsedRealtime(), ticks.toMap(), khz.toMap(), gpuHz, busy, power.toList(), dsp.toList())
                            ticks.clear(); khz.clear(); gpuHz = null; busy = null; power.clear(); dsp.clear()
                        }
                    }
                }
            }
        } catch (_: java.io.IOException) { /* closed or unsupported */ }
        finally { ready.countDown() }
    }.apply { name = "gigaam-benchmark-sampler"; isDaemon = true; start() }

    val privileged get() = uid == 0

    fun append(report: StringBuilder, begin: Long, end: Long) {
        val rows = data.filter { it.t in begin..end }
        val cpus = rows.flatMap { it.ticks.keys + it.khz.keys }.distinct().sorted()
        report.appendLine("System sample (~1 Hz, all tasks): " + rows.size + "; root=" + privileged)
        report.appendLine("Per-core busy excludes idle/I/O wait; MHz is sampled policy frequency, not cycle residency.")
        if (cpus.isEmpty()) report.appendLine("Per-core system counters: unavailable.")
        val pairs = rows.zipWithNext()
        for (cpu in cpus) {
            val load = pairs.mapNotNull { (a, b) ->
                a.ticks[cpu]?.let { previous -> b.ticks[cpu]?.since(previous) }
            }
            val mhz = rows.mapNotNull { it.khz[cpu] }.map { it / 1000.0 }
            report.appendLine("CPU" + cpu + " busy avg/max %: " + stats(load) + "; MHz avg/max: " + stats(mhz))
        }
        report.appendLine("Adreno GPU busy avg/max %: " + stats(rows.mapNotNull { it.gpuBusy }) +
            "; MHz avg/max: " + stats(rows.mapNotNull { it.gpuHz }.map { it / 1e6 }))
        report.appendLine("NPU: provider profile confirms execution; dedicated utilization and watts are not inferred.")
        val dsp = rows.filter { it.dsp.isNotEmpty() }
        report.appendLine("Candidate vendor DSP/NPU devfreq fields, raw (availability and meaning are device-specific):")
        if (dsp.isEmpty()) report.appendLine("unavailable")
        for (sample in dsp) report.appendLine((sample.t - begin).toString() + " ms: " + sample.dsp.joinToString("; "))
        val supplies = rows.filter { it.power.isNotEmpty() }
        report.appendLine("Raw kernel power-supply readings every ~5 s, no unit conversion or cross-supply multiplication:")
        if (supplies.isEmpty()) report.appendLine("unavailable")
        for (sample in supplies) report.appendLine((sample.t - begin).toString() + " ms: " + sample.power.joinToString("; "))
        val gaugeRows = supplies.mapNotNull { snapshot ->
            val power = snapshot.power.map { it.split(' ', limit = 4) }.filter { it.size == 4 }
            val online = power.filter { it[2] == "online" && it[1] != "Battery" }
            if (online.isEmpty() || online.any { it[3] != "0" }) return@mapNotNull null
            val b = power.filter { it[0] == "battery" && it[1] == "Battery" }.associate { it[2] to it[3] }
            if (!b["status"].equals("Discharging", ignoreCase = true)) return@mapNotNull null
            val current = b["current_now"]?.toLongOrNull() ?: return@mapNotNull null
            val voltage = b["voltage_now"]?.toLongOrNull() ?: return@mapNotNull null
            val charge = b["charge_counter"]?.toLongOrNull() ?: return@mapNotNull null
            GaugeSample(snapshot.t, current, voltage, charge)
        }
        val gauge = if (gaugeRows.size == supplies.size) gaugeEstimate(gaugeRows) else null
        if (gauge != null) {
            report.appendLine("Kernel battery estimate: " + n(gauge.watts) + " W; " +
                "raw current scale matches " + gauge.unit + " against charge-counter drop " + n(gauge.batteryMah) +
                " mAh over " + n(gauge.measuredSeconds) + " s, assuming exposed voltage is for the battery.")
        } else report.appendLine("Kernel battery watts: not established (need consistent unplugged charge-counter drop and current units).")
        if (rows.isEmpty()) return
        report.appendLine("System samples (relative ms; busy in % and frequency in MHz; '-' unavailable):")
        report.appendLine("ms\t" + cpus.joinToString("") { "CPU" + it + "_busy\tCPU" + it + "_MHz\t" } + "GPU_busy\tGPU_MHz")
        for (i in rows.indices) {
            val r = rows[i]
            val previous = rows.getOrNull(i - 1)
            report.append(r.t - begin).append('\t')
            for (cpu in cpus) {
                val load = previous?.ticks?.get(cpu)?.let { r.ticks[cpu]?.since(it) }
                report.append(n(load)).append('\t').append(n(r.khz[cpu]?.div(1000.0))).append('\t')
            }
            report.append(n(r.gpuBusy)).append('\t').appendLine(n(r.gpuHz?.div(1e6)))
        }
    }

    override fun close() {
        child.destroy()
        if (child.isAlive) child.destroyForcibly()
        reader.interrupt()
    }

    companion object {
        private val POWER_FIELD = Regex("[A-Za-z0-9_+.,:%-]{1,64}")
        private val SPACE = Regex("\\s+")
        private fun core(p: List<String>) = p.getOrNull(1)?.removePrefix("cpu")?.toIntOrNull()?.takeIf { it in 0..63 }
        private fun n(v: Double?) = v?.let { String.format(java.util.Locale.ROOT, "%.1f", it) } ?: "-"
        private fun stats(v: List<Double>) = if (v.isEmpty()) "n/a" else n(v.average()) + "/" + n(v.maxOrNull())

        fun open(context: Context, useRoot: Boolean, active: () -> Unit): DeviceSampler? {
            val script = context.resources.openRawResource(R.raw.benchmark_sampler).bufferedReader().use { it.readText() }
            val commands = if (useRoot) listOf("su", "/system/bin/sh") else listOf("/system/bin/sh")
            for (program in commands) {
                active()
                val process = try { ProcessBuilder(program, "-c", script).redirectErrorStream(true).start() }
                              catch (_: java.io.IOException) { continue }
                val sampler = DeviceSampler(process)
                var keep = false
                try {
                    for (attempt in 0 until (if (program == "su") 120 else 10)) {
                        active()
                        if (sampler.ready.await(250, TimeUnit.MILLISECONDS)) {
                            if (sampler.uid != null && (program != "su" || sampler.privileged)) {
                                keep = true
                                return sampler
                            }
                            break
                        }
                    }
                } finally { if (!keep) sampler.close() }
            }
            return null
        }
    }
}
