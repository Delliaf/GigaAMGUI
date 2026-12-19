package dev.dubr1k.gigaam.benchmark

import org.junit.Assert.*
import org.junit.Test

class FuelGaugeTest {
    private fun samples(raw: Long) = (0..6).map { GaugeSample(it * 5000L, raw, 3_700_000, 2_000_000 - it * 1000L) }
    @Test fun calibratesBothCurrentScalesAgainstTheSameDischarge() {
        for ((raw, unit) in listOf(720L to "mA", -720000L to "uA")) {
            val result = checkNotNull(gaugeEstimate(samples(raw)))
            assertEquals(unit, result.unit)
            assertEquals(2.664, result.watts, 0.0001)
        }
    }
    @Test fun doesNotGuessIfTheGaugeDoesNotSupportTheScale() {
        assertNull(gaugeEstimate(samples(30)))
        assertNull(gaugeEstimate(samples(720).map { it.copy(chargeUah = 2_000_000) }))
        assertNull(gaugeEstimate(samples(720).mapIndexed { i, it -> if (i == 3) it.copy(rawCurrent = -720) else it }))
    }
}
