package dev.dubr1k.gigaam.benchmark

import kotlin.math.abs

internal data class GaugeSample(val t: Long, val rawCurrent: Long, val voltageUv: Long, val chargeUah: Long)
internal data class GaugeEstimate(val unit: String, val measuredSeconds: Double, val batteryMah: Double,
                                  val currentA: Double, val watts: Double)

/** Calibrate vendor raw units against the same gauge's observed charge drop, never a fixed multiplier for OPPO. */
internal fun gaugeEstimate(samples: List<GaugeSample>): GaugeEstimate? {
    if (samples.size < 5) return null
    if (samples.any { it.rawCurrent !in -25_000_000L..25_000_000L ||
        it.chargeUah <= 0L || it.voltageUv !in 2_500_000L..11_000_000L }) return null
    if (samples.any { it.rawCurrent > 0 } && samples.any { it.rawCurrent < 0 }) return null
    val pairs = samples.zipWithNext()
    if (pairs.any { (a, b) -> b.t - a.t !in 1..9000 || b.chargeUah > a.chargeUah }) return null
    val seconds = (samples.last().t - samples.first().t) / 1000.0
    val drop = samples.first().chargeUah - samples.last().chargeUah
    if (seconds < 20.0 || drop < 1_000L) return null
    val ampFromCharge = drop / 1e6 * 3600.0 / seconds
    var iSum = 0.0
    var pSum = 0.0
    for ((a, b) in pairs) {
        val dt = (b.t - a.t) / 1000.0
        iSum += dt * (abs(a.rawCurrent) + abs(b.rawCurrent)) / 2.0
        pSum += dt * (abs(a.rawCurrent) * a.voltageUv.toDouble() + abs(b.rawCurrent) * b.voltageUv.toDouble()) / 2.0
    }
    val rawMean = iSum / seconds
    val candidates = listOf("uA" to 1e-6, "mA" to 1e-3).filter { (_, scale) ->
        (rawMean * scale / ampFromCharge) in 0.6..1.6
    }
    val (unit, scale) = candidates.singleOrNull() ?: return null
    return GaugeEstimate(unit, seconds, drop / 1000.0, rawMean * scale, pSum / seconds * scale / 1e6)
}
