package dev.dubr1k.gigaam.benchmark

import org.junit.Assert.*
import org.junit.Test

class DeviceSamplerTest {
    @Test fun excludesGuestAndIoWaitFromBusy() {
        val a = CpuTicks.parse("100 0 100 900 20 0 0 0 20 0".split(" "))!!
        val b = CpuTicks.parse("120 0 110 960 30 0 0 0 40 0".split(" "))!!
        assertEquals(30.0, b.since(a)!!, 0.00001)
    }

    @Test fun invalidCountersAreUnavailableNotZero() {
        assertNull(CpuTicks.parse(listOf("bad", "1", "2", "3")))
        assertNull(CpuTicks(101, 81).since(CpuTicks(100, 82)))
        assertNull(gpuBusyRatio(listOf("90", "0")))
        assertNull(gpuBusyRatio(listOf("101", "100")))
        assertEquals(25.0, gpuBusyRatio(listOf("25", "100"))!!, 0.00001)
        assertEquals(0.0, gpuBusyRatio(listOf("0", "100"))!!, 0.00001)
    }
}
